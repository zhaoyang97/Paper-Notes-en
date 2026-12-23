---
title: >-
  [Paper Note] FastKernels: Benchmarking GPU Kernel Generation in Production
description: >-
  [ICLR 2027][LLM Evaluation][GPU Kernel Generation] FastKernels benchmarks LLM kernel agents across 384 compositional L1-L4 tasks from 47 real architectures with end-to-end MacroEval, showing 1.6-6.6x isolated speedups shrink to at most 1.25x in production and kernel-level scores mis-rank agents.
tags:
  - ICLR 2027
  - LLM Evaluation
  - GPU Kernel Generation
  - Compositional Benchmark
  - Production Inference
date: 2026-12-19
content_hash: 6546f23810861f14
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/fastkernels_benchmarking_gpu_kernel_generation_in_production/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/fastkernels_benchmarking_gpu_kernel_generation_in_production/) for clean math rendering, diagrams, and cross-venue search.

# FastKernels: Benchmarking GPU Kernel Generation in Production

**Conference**: ICLR 2027  
**arXiv**: [2605.23215](https://arxiv.org/abs/2605.23215)  
**OpenReview**: [https://openreview.net/forum?id=ny2OH3jQ7q](https://openreview.net/forum?id=ny2OH3jQ7q)  
**Code**: [https://github.com/Snowflake-AI-Research/fastkernels](https://github.com/Snowflake-AI-Research/fastkernels)  
**Area**: LLM Evaluation  
**Keywords**: GPU Kernel Generation, LLM Agent Evaluation, Production Inference Benchmark, Compositional Task Hierarchy, MacroEval  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/fastkernels_benchmarking_gpu_kernel_generation_in_production/](https://en.papernotes.org/ICLR2027/llm_evaluation/fastkernels_benchmarking_gpu_kernel_generation_in_production/)  

## TL;DR
This paper introduces FastKernels, a production-aligned GPU kernel generation benchmark spanning 384 compositional L1–L4 tasks from 47 real model architectures and an end-to-end cross-architecture metric (MacroEval); a 6,900-agent-hour study of five agents reveals that 1.6–6.6× isolated kernel speedups shrink to at most 1.25× end to end, only 20% of winning kernel sets run correctly as-is, and kernel-level leaderboards mis-rank agents.

## Background & Motivation
LLM-based agents for GPU kernel generation have made rapid progress—spanning RL-trained specialized models and long-horizon agents equipped with profiler feedback—achieving strong scores on benchmarks such as KernelBench, robust-kbench, SOL-ExecBench, TritonBench, CUDABench, and FlashInfer-Bench. Yet CUDA and Triton kernels that win in sandbox evaluation routinely break or regress once integrated into production inference engines like vLLM and SGLang.

The underlying failure is benchmark–production misalignment. Existing suites mostly assemble tasks bottom-up as isolated single-GPU operators with synthetic inputs, simplified interfaces, and weak PyTorch baselines (or theoretical hardware bounds), while treating task levels as independent rather than composable into full inference pipelines. This rewards kernels that are fast in isolation but brittle in deployment, masking module interface mismatches, `torch.compile` tracing and CUDA-graph capture conflicts, dynamic engine shapes under continuous batching, multi-GPU tensor-parallel communication overlap, and numerical drift that only surfaces at full-model scale.

FastKernels approaches the problem top-down from real model architectures and anchors evaluation directly on the production inference path. **Core idea: derive a compositional L1–L4 task hierarchy with production-matched module interfaces from 47 representative architectures (covering 94.6% of HuggingFace Transformers), evaluate candidates on captured real workloads at both the kernel level and inside full-model production executions, and rank agents via MacroEval on valid end-to-end speedup so leaderboard scores predict deployment outcomes.**

## Method

### Overall Architecture
FastKernels connects four stages into a unified benchmarking pipeline: top-down compositional task construction, production workload capture, two-tier evaluation, and cross-architecture scoring. Starting from 47 real architectures across 8 categories, it decomposes inference paths into 384 module-compatible L1–L4 tasks (including tensor-parallel collectives). `fastkernels capture` executes public serving workloads inside production runtimes to record reconstructable constructor recipes and real tensor shapes; agents optimize the captured operators with fast kernel-level feedback (`fastkernels bench`), after which winning sets are substituted into full-model production runs (`fastkernels eval`) and aggregated by MacroEval into a deployment-grounded leaderboard.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["47 Real Architectures & Public Workloads"] --> B["Top-Down Compositional Task Hierarchy<br/>L1 Primitives→L2 Fused→L3 Layers→L4 Models"]
    B --> C["Production-Matched Interfaces & Multi-GPU Comms<br/>vLLM/SGLang Signatures & Real NCCL Groups"]
    C --> D["Two-Tier Evaluation Stack & Workload Capture<br/>capture Real Shapes→bench Fast Loop→eval Full Models"]
    D -->|Independent / Composed / Sequential Sets| E["MacroEval Cross-Architecture Metrics<br/>Noise-Calibrated Correctness + Thr/Lat Blend + Zero-on-Fail"]
    E --> F["Deployment-Grounded Leaderboard & Drop-In Kernels"]
```

### Key Designs

**1. Top-Down Compositional Task Hierarchy: Bridging isolated operator tuning and full-model assembly**

To eliminate synthetic operator combinations and disconnected task levels, FastKernels starts from 47 frontier architectures across 8 categories—dense and MoE LLMs, linear attention and SSMs, vision/video/audio generation, multimodal VLMs, edge and detection, 3D/robotics/science, recommendation/retrieval, and world models, spanning 1.58-bit to FP32—and recursively decomposes their forward passes into 384 unique tasks: 108 L1 primitives (GQA/MLA, RMSNorm, SwiGLU, RoPE, quantization), 155 L2 fused operators (residual-add + RMSNorm + quantization, MoE routing and grouped GEMM), 74 L3 full layers/blocks (transformer decoder layers, SSM scan blocks), and 47 L4 end-to-end models. Reimplementing every architecture in HuggingFace Transformers (commit `89b6b17`) using only these existing operators confirms 94.6% (472/499) functional coverage within dtype-dependent tolerances, with only 5 architectures requiring genuinely new primitives.

Crucially, the hierarchy is executable rather than merely taxonomic: higher-level baselines import lower-level modules via relative imports, matching how production frameworks compose layers. This enables three evaluation modes: independent (`--standalone`, resolving lower-level imports to production baselines), composed (activating all agent-generated winners together), and sequential (regenerating L2/L3 candidates on top of frozen lower-level winners). The design supports dynamic-programming-style kernel reuse while exposing the composition effect—correctness breaks and speed drops that only emerge when agent-written modules interact.

**2. Production-Matched Interfaces & Multi-GPU Communication: Removing sandbox-to-engine friction**

Prior benchmarks often wrap operators in standalone single-file scripts or isolate multi-GPU collectives into standalone microbenchmarks, leaving winning kernels incompatible with real engines. FastKernels pairs each model family with its state-of-the-art production library (e.g., vLLM for LLMs, SGLang for speculative decoding, FLA for linear attention, diffusers/timm for vision) and aligns every task's `__init__` and `forward` signatures at the `nn.Module` level. As a result, a winning candidate can substitute directly into production code without interface refactoring.

For distributed inference, FastKernels embeds tensor-parallel (TP 2–8) communication directly into the hierarchy: custom IPC all-reduce at L1, row/column-parallel linear and MoE layers issuing collectives at L2, and fused collective + residual-norm decoder layers at L3. In kernel-level benchmarking, collectives execute inside real NCCL groups matching the captured TP degree; end to end, they share the live execution schedule with compute kernels, catching cases where a kernel faster on a single GPU slows down distributed serving.

**3. Two-Tier Evaluation Stack & Workload Capture: Combining fast iteration with end-to-end fidelity**

To prevent synthetic-shape overfitting without making agent iteration prohibitively slow, FastKernels separates fast kernel feedback from end-to-end ground truth while driving both from real workload capture. `fastkernels capture` runs each scenario end to end on public datasets (WildChat, Parti-prompts, COCO, etc.), wrapping every baseline `nn.Module` to record reconstructable constructor recipes and forward tensor shapes, dtypes, and non-contiguous strides. Canonical deduplication compresses 12.4M L1–L3 calls on the default 11-model B200 capture (48 workloads, 133 operators) into 87.7K distinct cases, from which up to 5 cases per operator (smallest, median, largest, plus most frequent; 582 total) are selected after dual verification via forward pre-hooks and a mock continuous-batching/chunked-prefill scheduler replay.

At the kernel tier (`fastkernels bench`), each candidate is rebuilt alongside its baseline in an isolated process with shared weights, reward-hack checks, L2 cache flushing, and 10 warm-up + 50 CUDA-event timed iterations. For operators with data-dependent control flow (e.g., MoE routing, sparse MLA, Gaussian tile intersection, where random tensors distort routing load), the kernel tier supports replaying golden inputs captured from real runs. At the end-to-end tier (`fastkernels eval`), candidate sets execute inside full models with continuous batching, chunked prefill, `torch.compile`, and CUDA graphs on real requests, integrated with NCU/NSYS profiling and MLflow lineage tracking.

**4. MacroEval Cross-Architecture Metrics: Grounding the leaderboard in deployability and family balance**

Because model families emit heterogeneous outputs (tokens, embeddings, boxes, mel-spectrograms, robot trajectories) and exhibit different throughput–latency tradeoffs, MacroEval computes a family-specific raw discrepancy $d_{i,r} = D_f(y_{\mathrm{cand},i,r}, y_{\mathrm{ref},i,r})$ per request (using teacher-forced top-1 disagreement for autoregressive models to avoid benign free-running divergence) and maps it to a calibrated correctness score in $[0,1]$:

$$
C_{i,r} = \begin{cases}
1, & d_{i,r} \le g_i, \\
\dfrac{f_i - d_{i,r}}{f_i - g_i}, & g_i < d_{i,r} < f_i, \\
0, & d_{i,r} \ge f_i.
\end{cases}
$$

The indistinguishability threshold $g_i$ is calibrated automatically per model from a "noise run"—re-executing the production reference in a fresh process with a cold compile cache and taking the 95th percentile of per-sample discrepancy (floor $10^{-3}$)—while the failure threshold is fixed at $f_i = 0.5$. A model is valid ($\operatorname{valid}_i = 1$) only if it finishes without error and achieves mean correctness $C_i \ge \tau_i$ (default $\tau_i = 0.9$).

For valid models, performance blends throughput and latency speedups geometrically (default $\lambda = 0.5$ to prevent trading latency for throughput), and the final leaderboard score takes a macro-family arithmetic average that assigns zero to any invalid model:

$$
s_i = \left(s_i^{\mathrm{thr}}\right)^{\lambda}\left(s_i^{\mathrm{lat}}\right)^{1-\lambda}, \qquad
q_i = \begin{cases} s_i, & \text{if the run executes and } C_i \ge \tau_i, \\ 0, & \text{otherwise}, \end{cases} \qquad
\mathrm{Score} = \frac{1}{|\mathcal{F}|}\sum_{f \in \mathcal{F}}\frac{1}{|B_f|}\sum_{i \in B_f} q_i.
$$

Using an arithmetic macro-average across families gives all 8 model categories equal weight and guarantees strict monotonicity on failures (avoiding the geometric-mean pitfall where dropping a failing model inflates the score or inserting a zero collapses it). Conditional geometric speedup $S_{\mathrm{macro}}$, macro-correctness $C_{\mathrm{macro}}$, and macro-coverage $\mathrm{Cov}_{\mathrm{macro}}$ are reported alongside as diagnostics.

## Key Experimental Results

### Main Results
Five representative agents—Dr. Kernel (RL-trained), KDA and AKO (MLSys 2026 FlashInfer contest winners), and Claude Code and Codex (out-of-the-box coding agents)—were evaluated on 8× NVIDIA B200 SXM across the default 11-model set (48 workloads, 133 L1–L3 operators), totaling 6,914 agent-hours and 41.9B tokens. End-to-end deployment uses a uniform 16-attempt drop-and-retry budget to find a deployable subset.

| Agent | Mode | Valid | $\mathrm{Cov}_{\mathrm{macro}}$ | $C_{\mathrm{macro}}$ | $S_{\mathrm{macro}}$ ($\lambda=0.5$) | Thr. | Lat. | MacroEval Score | Rank | All Winners Valid |
|-------|------|-------|-----------------------------------|----------------------|--------------------------------------|------|------|-----------------|------|-------------------|
| **KDA** | Independent | **11/11** | **1.00** | **0.98** | 1.13× | 1.08× | 1.19× | **1.138** | **1** | 4/11 |
| **AKO** | Sequential | 9/11 | 0.83 | 0.82 | **1.25×** | 1.08× | **1.44×** | 1.082 | 2 | 2/11 |
| **KDA** | Sequential | **11/11** | **1.00** | **0.98** | 1.04× | 1.03× | 1.05× | 1.056 | 3 | **6/11** |
| Unchanged baseline | — | 11/11 | 1.00 | 1.00 | 1.00× | 1.00× | 1.00× | 1.000 | 4 | 11/11 |
| **Codex** | Sequential | 8/11 | 0.71 | 0.71 | 1.10× | 1.11× | 1.08× | 0.814 | 5 | 1/11 |
| **Dr. Kernel** | Sequential | 9/11 | 0.75 | 0.75 | 0.99× | 1.02× | 0.96× | 0.743 | 6 | 2/11 |
| **Dr. Kernel** | Independent | 9/11 | 0.75 | 0.85 | 0.98× | 1.01× | 0.95× | 0.739 | 7 | 2/11 |
| **AKO** | Independent | 7/11 | 0.56 | 0.65 | 1.15× | **1.13×** | 1.16× | 0.664 | 8 | 1/11 |
| **Claude Code** | Sequential | 7/11 | 0.56 | 0.55 | 1.11× | 1.09× | 1.14× | 0.638 | 9 | 1/11 |
| **Claude Code** | Independent | 6/11 | 0.52 | 0.61 | 1.09× | 1.08× | 1.11× | 0.574 | 10 | 2/11 |
| **Codex** | Independent | 5/11 | 0.33 | 0.33 | 0.96× | 0.98× | 0.94× | 0.328 | 11 | 1/11 |

For direct comparison, the kernel-level results on the same B200 default set (47 L1, 64 L2, 21 L3 targets) show much larger isolated speedups and a conflicting ranking (Corr.: passing all cases; Geo.: geomean speedup over correct operators; composed and sequential rows contain winners only):

| Agent | Mode | L1 Corr. / Geo. | L2 Corr. / Geo. | L3 Corr. / Geo. | L3 `fast1` / `fast2` |
|-------|------|-----------------|-----------------|-----------------|----------------------|
| **Dr. Kernel** | Independent / Composed / Sequential | 31 (0.93×) / 18 (1.29×) / 18 (1.29×) | 18 (0.59×) / 5 (1.07×) / 5 (1.40×) | 4 (0.97×) / 1 (1.03×) / 2 (1.16×) | 1/0 · 1/0 · 2/0 |
| **Claude Code** | Independent / Composed / Sequential | 47 (1.81×) / 42 (1.79×) / 42 (1.76×) | 64 (2.66×) / 54 (3.52×) / 57 (3.21×) | 20 (4.74×) / 14 (6.28×) / 20 (4.50×) | 19/16 · 14/12 · 20/15 |
| **KDA** | Independent / Composed / Sequential | 47 (1.64×) / 43 (1.69×) / 43 (1.68×) | 63 (2.56×) / 51 (2.62×) / 57 (2.30×) | 20 (3.05×) / 11 (3.45×) / 20 (2.86×) | 18/14 · 11/9 · 20/14 |
| **AKO** | Independent / Composed / Sequential | 45 (1.84×) / 45 (1.87×) / 45 (1.86×) | 64 (3.35×) / 60 (3.54×) / 59 (3.51×) | 18 (6.48×) / 14 (6.59×) / 20 (6.55×) | 18/17 · 14/13 · 20/17 |
| **Codex** | Independent / Composed / Sequential | 47 (1.62×) / 41 (1.76×) / 41 (1.75×) | 64 (2.87×) / 47 (3.52×) / 56 (2.90×) | 19 (2.92×) / 5 (5.79×) / 18 (3.95×) | 18/12 · 5/4 · 18/11 |

### Ablation Study
Pooling each agent's independent and sequential candidate sets across models (per `(model, kernel)` pair, Table 16 in the paper) breaks down why kernel-level winners fail in end-to-end deployment:

| Agent (Ind. + Seq.) | Requested | Kept | Compile Conflict (Comp.) | Engine Shape Crash (Run.) | Hang/Import (T/O+Imp.) | Wrong Output (Inc.) | All-Winner Crash / Broken Models | Not Converged Models |
|---------------------|-----------|------|--------------------------|---------------------------|------------------------|---------------------|----------------------------------|----------------------|
| **Dr. Kernel** | 107 | 56 | 12 | 14 | 0 | 9 | 12 / 6 | 3 |
| **Claude Code** | 365 | 178 | 23 | 19 | 2 | 5 | 14 / 5 | 8 |
| **KDA** | 364 | **338** | 11 | 14 | 1 | **0** | 12 / **0** | **0** |
| **AKO** | 391 | 239 | 15 | 33 | 2 | 5 | 15 / 3 | 5 |
| **Codex** | 333 | 129 | 23 | 47 | 2 | 8 | 19 / 1 | 8 |

Sensitivity analyses further confirm benchmark stability: (1) expanding the kernel-tier budget from 5 to 10 and 25 cases per operator only reduces passing operators from 1,519 to 1,481 and leaves independent/sequential agent ordering unchanged; (2) re-running kernel-level checks under `torch.compile` and CUDA-graph replay catches only 10/83 compilation conflicts and 36/127 engine-shape drops, leaving most integration failures detectable only end to end; and (3) halving or doubling MacroEval thresholds $g_i, f_i$ preserves KDA Independent at Rank 1.

### Key Findings
- **Validated production-parity baselines**: Across all 47 architectures on B200, FastKernels baselines achieve 1.22× throughput and 1.15× latency geometric-mean parity against upstream production frameworks (1.19× / 1.15× across 46 architectures on H200), with largest gains in linear attention (1.45×) and recommendation (1.51×). Daily drift tracking between vLLM 0.18.0 and 0.26.0 (127 days) measures only 1–9% median model drift.
- **Isolated speedups collapse and break in deployment**: Kernel-level gains of 1.6–6.6× shrink to 0.96–1.25× end to end (concentrated in kernel-dominated models like YOLOv10 up to 2.2×, OpenFold3 1.7×, and GLA 1.5×, while LLM serving stays within 6% of production). Only 22 of 110 all-winner deployments (20%) run correctly unchanged, with 86% of identified drops caused by compilation-stack conflicts (e.g., raw C++ extensions opaque to `torch.compile` or specialized dynamic batch shapes) or unseen runtime engine shapes.
- **Kernel-level leaderboards invert agent rankings**: In isolation, Claude Code matches or beats KDA at every level (L3: 20 vs. 20 correct, 4.74× vs. 3.05×), yet KDA achieves a 2× higher MacroEval score (1.138 vs. 0.574). The decisive factor is deployability rather than peak speed (1.13× vs. 1.09×): KDA produces 11/11 valid models with zero silent corruptions versus 6/11 for Claude Code.
- **Strong composition effects and sequential recovery**: Activating an agent's own lower-level winners breaks 37% (26/71) of independent L3 winners (13/18 for Codex) and cuts surviving KDA/AKO L3 speedups by 12–14% (up to 76% on individual blocks like `yolov10_backbone`, 30.3× → 7.2×). Sequential regeneration on frozen lower-level winners lifts correct L3 winners from 45 to 80 and boosts AKO and Codex MacroEval scores from 0.664 / 0.328 to 1.082 / 0.814.

## Highlights & Insights
- **Executable dynamic-programming task hierarchy**: Rather than labeling operators with static difficulty tiers, FastKernels wires L1–L4 modules through real Python imports. This turns cross-level composition from an unmeasured blind spot into an explicit evaluation and optimization axis.
- **Cold-compile noise runs for cross-modal correctness calibration**: Measuring reference-vs-reference nondeterminism in a fresh cold-compile process and setting $g_i$ at the 95th percentile cleanly normalizes correctness across tokens, images, boxes, and trajectories without brittle hand-tuned thresholds—a reusable pattern for any cross-architecture compiler or quantization benchmark.
- **Golden-input replay for data-dependent operators**: The Qwen3-VL MoE gate case study proves that random tensors (Gini 0.232) and random tokens (Gini 0.480) both misrepresent real WildChat routing (Gini 0.339, sharing only 4/16 hot experts), underscoring why captured golden inputs are essential for realistic operator benchmarking.
- **Review loops and stack compatibility outweigh isolated micro-benchmark speed**: KDA and Claude Code both rely on Claude Opus 5, yet KDA's multi-phase planning, separate reviewer, and profiling skills yield dramatically higher production survival (338/364 kept kernels, 0 silent corruptions), signaling where kernel-agent research should focus next.

## Limitations & Future Work
- **Functional coverage vs. downstream accuracy and hardware scope**: The 94.6% HuggingFace coverage audit checks relative L2 equivalence over a few forward passes (some with random weights) rather than full task accuracy, and agent rankings are measured on locked-clock B200 SXM across the 11-model default set; rankings may shift on other GPUs or architectures.
- **Synthesized kernel-tier values and unmatched agent budgets**: Default kernel-tier runs synthesize values from captured shapes (true data-dependent fidelity requires golden inputs or end-to-end evaluation), and agents run under their default production configurations (321 agent-hours for Codex vs. 2,512 for KDA) rather than an equalized token cap, while evolutionary search frameworks were excluded due to cost.
- **Future directions**: Pull `torch.compile`, CUDA-graph, and dynamic-shape compatibility checks directly into agents' inner optimization loops; design lightweight end-to-end proxy feedback to cut multi-thousand-hour optimization costs; and extend MacroEval to training backward kernels and multi-node communication topologies.

## Related Work & Insights
- **vs KernelBench / robust-kbench / TritonBench / CUDABench**: Earlier suites evaluate isolated single-GPU operators against PyTorch baselines on synthetic shapes; FastKernels derives 384 composable tasks from 47 real models against production inference kernels and proves that isolated scores fail to predict end-to-end rankings.
- **vs SOL-ExecBench**: SOL-ExecBench scores automatically extracted subgraphs against B200 speed-of-light hardware bounds, ideal for roofline gap analysis; FastKernels benchmarks empirically against version-pinned production software (with drift CI) to measure whether generated kernels actually beat deployed systems.
- **vs FlashInfer-Bench**: FlashInfer-Bench integrates with an inference engine but targets FlashInfer-internal LLM dispatch operators; FastKernels aligns at the `nn.Module` boundary across 8 diverse model categories beyond LLMs.
- **vs CommBench / ParallelKernelBench**: These concurrent benchmarks cover broader multi-GPU communication patterns (NVLink/RDMA and fused multi-GPU ops) in isolation; FastKernels complements them by embedding tensor-parallel collectives inside the live compute schedule of full serving models.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First production-aligned benchmark combining a compositional L1–L4 hierarchy, drop-in module interfaces, and end-to-end MacroEval for GPU kernel agents.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive B200/H200 validation across 47 architectures, a 499-model HF coverage audit, 127-day drift tracking, and 6,900 agent-hours with thorough failure attribution.
- Writing Quality: ⭐⭐⭐⭐⭐ Sharp problem framing, well-motivated metric design, and comprehensive engineering appendices that make the entire stack reproducible.
- Value: ⭐⭐⭐⭐⭐ Delivers an open, high-coverage evaluation suite and concrete empirical evidence redirecting kernel-agent research from sandbox speedups to production deployability.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] arXiv2Table: Toward Realistic Benchmarking and Evaluation for LLM-Based Literature-Review Table Generation](../../ACL2026/llm_evaluation/arxiv2table_toward_realistic_benchmarking_and_evaluation_for_llm-based_literatur.md)
- [\[ACL 2025\] Pap2Pat: Benchmarking Outline-Guided Long-Text Patent Generation with Patent-Paper Pairs](../../ACL2025/llm_evaluation/pap2pat_benchmarking_outline-guided_long-text_patent_generation_with_patent-pape.md)
- [\[ICLR 2026\] ExpertLongBench: Benchmarking Language Models on Expert-Level Long-Form Generation Tasks with Structured Checklists](../../ICLR2026/llm_evaluation/expertlongbench_benchmarking_language_models_on_expert-level_long-form_generatio.md)
- [\[ACL 2025\] NorEval: A Norwegian Language Understanding and Generation Evaluation Benchmark](../../ACL2025/llm_evaluation/noreval_a_norwegian_language_understanding_and_generation_evaluation_benchmark.md)
- [\[ICCV 2025\] Imbalance in Balance: Online Concept Balancing in Generation Models](../../ICCV2025/llm_evaluation/imbalance_in_balance_online_concept_balancing_in_generation_models.md)

</div>

<!-- RELATED:END -->

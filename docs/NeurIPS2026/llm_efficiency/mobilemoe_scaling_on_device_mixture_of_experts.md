---
title: >-
  [Paper Note] MobileMoE: Scaling On-Device Mixture of Experts
description: >-
  [NeurIPS 2026][LLM Efficiency][Mixture of Experts] MobileMoE formulates an on-device MoE scaling law under mobile memory and compute constraints, delivering 1.8-3.8x prefill and 2.2-3.4x decode speedups over dense baselines on commodity smartphones.
tags:
  - NeurIPS 2026
  - LLM Efficiency
  - Mixture of Experts
  - On-Device Deployment
  - Quantization-Aware Training
date: 2026-10-30
content_hash: 7ab9191cf270cd83
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_efficiency/mobilemoe_scaling_on_device_mixture_of_experts/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_efficiency/mobilemoe_scaling_on_device_mixture_of_experts/) for clean math rendering, diagrams, and cross-venue search.

# MobileMoE: Scaling On-Device Mixture of Experts

**Web**: [https://en.papernotes.org/NeurIPS2026/llm_efficiency/mobilemoe_scaling_on_device_mixture_of_experts/](https://en.papernotes.org/NeurIPS2026/llm_efficiency/mobilemoe_scaling_on_device_mixture_of_experts/)  

> English edition: edited and audited with standardized glossary alignment.

**Conference**: NeurIPS 2026  
**arXiv**: [2605.27358](https://arxiv.org/abs/2605.27358)  
**Area**: LLM Efficiency  
**Keywords**: Mixture of Experts, On-Device Deployment, Scaling Laws, Quantization-Aware Training, Operator Fusion

## TL;DR
MobileMoE establishes a sub-billion active parameter MoE family optimized via an on-device scaling law under mobile memory and compute constraints, achieving 1.8-3.8x faster prefill and 2.2-3.4x faster decode on flagship smartphones at comparable INT4 weight footprints.

## Background & Motivation
Mixture-of-Experts (MoE) architectures have become the de facto backbone for frontier language models exceeding hundreds of billions of parameters, such as DeepSeek-V3, Qwen3-MoE, and Grok. By activating only a sparse fraction of specialized sub-networks per token, MoE cleanly decouples overall model parameter capacity from inference computational cost, delivering larger model capability without proportional FLOPs expansion. However, the edge landscape—spanning smartphones, wearables, and embodied robotic agents—has remained overwhelmingly dominated by compact dense architectures such as MobileLLM, MobileLLM-Pro, and SmolLM. Scaling MoE within the sub-billion active-parameter regime under strict edge hardware constraints has remained largely uncharted territory.

Deploying MoE on edge devices faces an acute hardware tension. Although flagship smartphone DRAM has expanded substantially (e.g., reaching 12GB to 16GB), providing the static capacity to house models with billions of total parameters, edge operating systems impose rigid app-level memory budgets (typically capped at 3-5GB). Crucially, mobile processors operate under severe memory bandwidth constraints and completely lack native runtime support for sparse MoE execution. Naively porting cloud MoE designs with dozens of routed experts to edge CPUs causes disastrous latency regressions: fragmented memory lookups across scattered sub-experts and high kernel-launch overheads quickly obliterate any theoretical FLOPs reduction. Furthermore, classical MoE scaling laws (such as Clark et al. and Ludziejewski et al.) presume massive distributed server clusters and high-precision weights, neglecting the physical edge reality where static INT4 weights and dynamic KV cache memory jointly dictate feasible deployment.

To bridge this fundamental gap, this paper formulates a generalized on-device MoE scaling law directly conditioned on mobile memory and compute boundaries, systematically deriving the optimal sub-billion active architecture paired with a full four-stage training recipe and custom mobile inference kernels. **Core idea: formulate an on-device MoE scaling law under joint DRAM and compute constraints to identify the sweet spot—moderate sparsity (8 experts), fine-grained granularity (8 sub-experts), and an always-on shared expert—and pair it with a four-stage training recipe and an ExecuTorch fused operator to establish a new Pareto frontier for edge LLMs.**

## Method

### Overall Architecture
MobileMoE designs, optimizes, and executes sub-billion-active sparse language models directly on edge devices. Given an input token sequence, token embeddings pass sequentially through a deep-and-thin transformer backbone where standard dense feed-forward networks (FFNs) are replaced with MoE layers consisting of fine-grained routed experts and an always-on shared expert. The complete pipeline integrates scaling-law-guided architectural design, a rigorous four-stage training progression (pre-training, mid-training, supervised fine-tuning, and INT4 quantization-aware training), and a tailored mobile runtime engine featuring custom kernel fusion and memory-mapped expert execution.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Token Sequence"] --> B["On-Device Scaling Law Guidance<br/>Derive memory and compute-optimal topology"]
    B --> C["Router Gating and Fine-Grained Dispatch<br/>Sigmoid independent scoring with Top-k selection"]
    B --> D["Always-On Shared Expert Pathway<br/>Unrouted dense representation channel"]
    C --> E["On-Device Operator Fusion and Execution<br/>Counting sort reordering and grouped GEMM"]
    D --> E
    E --> F["Output Hidden States and Next Token"]
```

### Key Designs

**1. On-Device MoE Scaling Law: Identifying the Pareto-Optimal Architecture**
Server-scale MoE models maximize parameter capacity assuming abundant cluster bandwidth, but mobile deployment enforces rigid caps on physical memory footprint (static quantized weights plus context KV cache) and per-step forward compute. To govern this trade-off, the authors formulate an on-device MoE scaling law:
$$
\mathcal{L}(N_{\text{act}}, D, \hat{E}, x) = A_{x}\hat{E}^{\delta_{x}}N_{\text{act}}^{\alpha_{x}+\gamma_{x}\ln\hat{E}} + B_{x}\hat{E}^{\omega_{x}}D^{\beta_{x}+\zeta_{x}\ln\hat{E}} + c_{x}
$$
The optimization problem minimizes loss $\mathcal{L}$ subject to training compute $F_{\text{train}}=6N_{\text{act}}D$, per-token inference forward compute $F_{\text{inf}}=2N_{\text{act}}$, and total persistent device memory $\mathcal{M}(N_{\text{total}}, T) = \frac{b_{w}}{8}N_{\text{total}} + \frac{b_{\text{kv}}}{8}\cdot 2Tn_{l}n_{\text{kv}}d_{h} \leq M$ (with $M \leq 5\,\text{GB}$). Systematic sweeps over the decoupled parameter axes reveal three decisive rules: first, scaling routed expert count $E$ under a fixed 5GB memory limit exhibits diminishing returns, with $E=8$ emerging as the optimal operating point (higher counts like $E=32$ experience optimization regression); second, subdividing each routed expert into $g=8$ fine-grained sub-experts (producing 64 total experts with top-8 routing) enhances expert combination flexibility and reduces validation loss without modifying total or active parameters; third, substituting 4 routed sub-expert slots with an always-on shared expert of equivalent size (yielding 60 routed experts with top-4 routing plus 1 shared expert) provides a steady generalist foundation and improves multi-GPU expert parallelism throughput during training. This sweet-spot configuration defines MobileMoE-S (0.3B active / 1.3B total), MobileMoE-M (0.5B active / 2.8B total), and MobileMoE-L (0.9B active / 5.3B total).

**2. Robust Four-Stage Edge MoE Training Recipe: Overcoming Optimization Fragility**
Training MoE at sub-billion active parameter scales is notoriously prone to routing collapse and gradient variance. The authors address this via a multi-stage regimen. Pre-training (PT) operates on ~6T open-license tokens with auxiliary-loss-free load balancing ($\lambda_{lb}=10^{-3}$ bias adjustment) and router z-loss ($\lambda_{z}=10^{-4}$), employing sigmoid gating and keeping all router calculations in FP32 precision to guarantee numerical stability. Grouped matrix multiplication (GMM) with drop-and-pad token dispatching ensures uniform batched tensor processing. Mid-training (MT) scales context length from 2,048 to 8,192 over 500B domain-dense tokens (math, code, science, knowledge), sharpening sub-expert specialization. Supervised fine-tuning (SFT) trains across 80M diverse instruction pairs using dropless token dispatching, ensuring complete instruction-response pairs remain intact without truncation. Finally, Quantization-Aware Training (QAT) applies symmetric group-wise INT4 quantization (group size 32) to all linear weights with dynamic INT8 activation quantization, while strictly maintaining router parameters in FP32 precision. This keeps the routing decision boundary stable and incurs only ~0.5% memory overhead.

**3. Tailored On-Device Fused MoE Operator: Converting Sparsity into Physical Speedup**
Existing edge inference engines (e.g., XNNPACK) only offer optimized kernels for dense linear projections, leaving fine-grained MoE layers burdened by high invocation latencies from dozens of microscopic matrix multiplications. To eliminate this bottleneck, a custom fused MoE operator is implemented in ExecuTorch: during dispatch, tokens within an inference batch are sorted by assigned expert IDs using in-place counting sort, grouping identical expert tokens contiguously in memory; each expert then computes its assigned slice via a single dense batched GEMM from torchao. Crucially, the entire sequence of sub-operations—including router top-$k$ selection, token dispatch, fused gate/up projections, SwiGLU activation, down projection, and weighted-scatter unpermute—is fused into a unified operator invocation. Combined with memory mapping (mmap) that only page-loads activated experts into RAM, MobileMoE-S achieves lower physical runtime memory (Peak RSS) at long contexts compared to dense alternatives.

## Key Experimental Results

### Main Results
Evaluated across 14 foundational benchmarks (covering commonsense, knowledge, science, reading comprehension, and reasoning) as well as 8 advanced benchmarks (math, code, instruction following), MobileMoE variants consistently redefine the Pareto efficiency frontier against dense and MoE baselines.

| Model | Type | Active / Total Params | MMLU (5-shot) | GSM8K (8-shot) | HumanEval (0-shot) | 14-Benchmark Avg |
|---|---|---|---|---|---|---|
| Gemma 3 270M | Dense | 270M / 270M | 26.5 | 5.8 | 12.8 | 32.5 |
| SmolLM2 360M | Dense | 362M / 362M | 25.9 | 10.0 | 0.0 | 35.8 |
| Qwen3.5 0.8B | Dense | 749M / 749M | 50.2 | 45.7 | 31.1 | 42.7 |
| MobileLLM-Pro | Dense | 1.1B / 1.1B | 38.7 | 31.8 | 59.8 | 40.0 |
| Llama 3.2 1B | Dense | 1.2B / 1.2B | 46.1 | 46.0 | 36.6 | 46.9 |
| OLMoE-1B-7B | MoE | 1.3B / 6.9B | 52.7 | 49.1 | 36.0 | 55.6 |
| **MobileMoE-S (SFT)** | MoE | **272M / 1.3B** | 42.6 | 52.2 | 44.5 | **46.7** |
| **MobileMoE-M (SFT)** | MoE | **528M / 2.8B** | 53.9 | 67.5 | 60.4 | **55.3** |
| **MobileMoE-L (SFT)** | MoE | **922M / 5.3B** | **60.1** | **77.6** | **65.2** | **60.1** |

### Ablation Study and Edge Runtime Profiling
Real-world profiling was performed across two flagship commercial smartphones: Samsung Galaxy S25 (Snapdragon 8 Elite, 4 CPU threads) and iPhone 16 Pro (Apple A18 Pro, 2 CPU threads & Metal GPU) using the ExecuTorch backend.

| Device & Backend | Model | INT4 Weight Memory | Prefill TTFT (1k prompt) | Decode Rate (1k prompt) | Peak RSS at 8k Context | 14-Task Avg (QAT) |
|---|---|---|---|---|---|---|
| Samsung S25 (CPU) | MobileLLM-Pro (Dense) | 0.55 GB | 4.26 s | 45.8 tok/s | 1.91 GB | 45.5% |
| Samsung S25 (CPU) | **MobileMoE-S (Ours)** | 0.68 GB | **2.01 s (2.1x)** | **112.0 tok/s (2.4x)** | **1.49 GB (-22%)** | 44.0% |
| Samsung S25 (CPU) | **MobileMoE-M (Ours)** | 1.48 GB | 4.32 s (1.0x) | 64.6 tok/s (1.4x) | 2.77 GB | 52.5% |
| Samsung S25 (CPU) | **MobileMoE-L (Ours)** | 2.75 GB | 8.99 s (0.5x) | 36.6 tok/s (0.8x) | 4.71 GB | 57.8% |
| iPhone 16 Pro (Metal GPU) | MobileLLM-Pro (Dense) | 0.55 GB | 1.20 s | 59.2 tok/s | - | 45.5% |
| iPhone 16 Pro (Metal GPU) | **MobileMoE-S (Ours)** | 0.68 GB | **0.32 s (3.8x)** | **151.3 tok/s (2.6x)** | - | 44.0% |

Architectural ablation runs on 500B tokens validate that fine-grained sub-experts ($g=8$) yield significantly lower validation loss than coarse-grained baselines ($g=1$) at identical parameter and compute counts. Furthermore, adding the shared expert ($s=\checkmark$) reduces loss while simultaneously cutting wall-clock training step time by ~12% on distributed clusters due to improved expert parallel dispatch efficiency.

### Key Findings
- **MoE Delivers Simultaneous Compute and Memory Savings on Mobile Hardware**: At matched INT4 weight memory footprints, MobileMoE-S achieves 2.2-3.4x faster decoding throughput and 1.8-3.8x lower time-to-first-token (TTFT). At 8k context length, its peak physical runtime memory (Peak RSS) is 22% lower than MobileLLM-Pro (1.49 GB vs. 1.91 GB) due to fewer transformer layers and narrower hidden dimensions reducing KV cache requirements.
- **Knowledge Capacity Exploits Sparse Scaling Best**: Parameter expansion via MoE yields the steepest performance slopes on factual recall (MMLU, TriviaQA) and long-context reading comprehension (DROP). MobileMoE-L (922M active) hits 60.1% on MMLU, substantially outperforming OLMoE-1B-7B (52.7%) with 30% fewer active parameters.
- **Delineated Functional Roles of Training Stages**: Commonsense reasoning saturates primarily during the 6T pre-training phase; mid-training is the primary driver of knowledge gains and context expansion; multi-step chain-of-thought reasoning (GSM8K leaping from 55.7% to 77.6%) is unlocked decisively by supervised fine-tuning under dropless dispatch.

## Highlights & Insights
- **First Formulation of Hardware-Constrained On-Device MoE Scaling**: Unlike server-side scaling laws focusing solely on parameter-FLOPs trade-offs, this work explicitly models physical DRAM limits (combining static INT4 weights and dynamic KV cache) as an optimization boundary, providing a definitive roadmap for sub-billion edge architectures.
- **Practical Deployment via Custom Kernel Fusion**: Rather than relying on simulation, the authors developed a fused counting-sort and grouped GEMM operator in ExecuTorch, proving that fine-grained MoE can run with minimal dispatch overhead on commercial mobile CPUs and GPUs.
- **Robust FP32 Router Strategy in INT4 QAT**: Retaining router weights in FP32 precision during 4-bit quantization-aware training incurs negligible memory overhead (~0.5%) but prevents catastrophic routing divergence, allowing INT4 models to retain over 95% of their BF16 capability across benchmarks.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: On-device profiling centered on mobile CPU and GPU backends (XNNPACK and MLX); deployment to proprietary neural processing units (NPUs) remains unexplored. Post-training is currently based on standard SFT without reinforcement learning or test-time compute reasoning.
- **Identified Limitations**: On pure multi-step symbolic reasoning tasks, MobileMoE still trails larger compact models like Qwen3.5 2B which benefit from thinking-enabled distillation, and continuous expert paging under dynamic routing could introduce battery and storage bandwidth overheads in continuous generation.
- **Improvement Directions**: Integrating speculative decoding and dynamic expert pruning on edge NPUs; incorporating reasoning-oriented distillation and reinforcement learning into the post-training recipe.

## Related Work & Insights
- **vs MobileLLM / MobileLLM-Pro**: MobileLLM relies on deep-and-thin dense architectures to maximize sub-billion parameter efficiency, but performance scaling linearly inflates inference FLOPs. MobileMoE preserves the deep-and-thin backbone aspect ratio while introducing fine-grained sparse experts, multiplying inference speed at equivalent on-device memory footprints.
- **vs OLMoE-1B-7B**: OLMoE pioneered small-scale MoE, but its coarse-grained routing and lack of a shared expert yield a 6.9B total parameter model that exceeds smartphone RAM budgets without custom mobile kernels. MobileMoE-L surpasses OLMoE across benchmarks while requiring 30% fewer active parameters and 23% smaller total parameter footprint.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the first on-device MoE scaling law integrating physical DRAM boundaries and achieves practical fused execution on smartphones.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 14-task foundational and 8-task advanced evaluations, detailed scaling-law ablation sweeps, and real-world latency/RAM profiling on multiple flagship mobile platforms.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivation, clear stage-by-stage progression, and highly cohesive narrative structure.
- Value: ⭐⭐⭐⭐⭐ Provides foundational theoretical and engineering blueprints for transitioning edge AI from dense to sparse architectures.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Routers Learn the Geometry of Their Experts: Geometric Coupling in Sparse Mixture-of-Experts](routers_learn_the_geometry_of_their_experts_geometric_coupling_in_sparse_mixture.md)
- [\[NeurIPS 2026\] Load Balancing Mixture of Experts with Similarity Preserving Routers](load_balancing_mixture_of_experts_with_similarity_preserving_routers.md)
- [\[NeurIPS 2026\] Emo: Pretraining Mixture of Experts for Emergent Modularity](emo_pretraining_mixture_of_experts_for_emergent_modularity.md)
- [\[ICLR 2026\] Towards Greater Leverage: Scaling Laws for Efficient Mixture-of-Experts Language Models](../../ICLR2026/llm_efficiency/towards_greater_leverage_scaling_laws_for_efficient_mixture-of-experts_language_.md)
- [\[ICML 2026\] Hyperparameter Transfer with Mixture-of-Experts Layers](../../ICML2026/llm_efficiency/hyperparameter_transfer_with_mixture-of-expert_layers.md)

</div>

<!-- RELATED:END -->

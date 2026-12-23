---
title: >-
  [Paper Note] MobileMoE: Scaling On-Device Mixture of Experts
description: >-
  [NeurIPS 2026][llm_efficiency][Mixture of Experts] Proposes the first sub-billion-active on-device MoE family (0.3B–0.9B active, 1.3B–5.3B total) based on joint memory-compute scaling laws, delivering 1.8–3.8x prefill and 2.2–3.4x decode speedup on smartphones.
tags:
  - NeurIPS 2026
  - llm_efficiency
  - Mixture of Experts
  - On-Device LLM
  - Efficient Inference
date: 2026-12-01
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_efficiency/mobilemoe_scaling_on-device_mixture_of_experts/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_efficiency/mobilemoe_scaling_on-device_mixture_of_experts/) for clean math rendering, diagrams, and cross-venue search.

# MobileMoE: Scaling On-Device Mixture of Experts

**Conference**: NeurIPS 2026  
**arXiv**: [2605.27358](https://arxiv.org/abs/2605.27358)  
**Area**: LLM Efficiency & Deployment  
**Keywords**: Mixture of Experts, On-Device Deployment, Scaling Laws, Quantization-Aware Training, Mobile Inference Kernel  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_efficiency/mobilemoe_scaling_on-device_mixture_of_experts/](https://en.papernotes.org/NeurIPS2026/llm_efficiency/mobilemoe_scaling_on-device_mixture_of_experts/)  

## TL;DR
Addressing stringent mobile compute and DRAM constraints, Meta introduces MobileMoE, the first sub-billion-active on-device MoE family (0.3B–0.9B active / 1.3B–5.3B total parameters), featuring an on-device scaling law, a four-stage training recipe, and custom fused kernels that yield 1.8–3.8x faster prefill and 2.2–3.4x faster decode on flagship smartphones.

## Background & Motivation
Mixture-of-Experts (MoE) architectures have become the de facto standard for state-of-the-art hundred-billion-parameter language models, allowing networks to decouple parameter capacity from inference cost by routing each token to a sparse subset of expert modules. However, small language models deployed on edge devices such as smartphones, wearables, and robotic agents remain overwhelmingly dense (e.g., MobileLLM, SmolLM). Edge deployment must operate under strictly bounded hardware limits: low compute capabilities, tight thermal envelopes, and restricted mobile DRAM budgets. Whether MoE can offer practical advantages in the sub-billion active-parameter regime, and how its architectures should be configured, has remained completely unexplored.

Traditional scaling laws (such as Chinchilla or standard server MoE scaling laws) were formulated under server environments where GPU VRAM is abundant and expert parallelism can be distributed across multi-node clusters. Directly porting these assumptions to mobile devices exposes a fundamental tension: total parameters ($N_{\text{total}}$) dictate the static INT4 model memory footprint and operating system RAM overhead, whereas active parameters ($N_{\text{act}}$) govern per-token runtime FLOPs and inference memory bandwidth. Without an explicit formulation that jointly incorporates device DRAM and inference compute constraints, scaling expert counts blindly risks running out of memory, while choosing coarse expert granularity fails to yield the specialization benefits of sparsity.

To bridge this gap and establish a new Pareto frontier for edge LLMs, this work formulates an on-device MoE scaling law tailored to joint mobile memory and compute constraints. **Core idea: by explicitly constraining mobile DRAM budgets (INT4 weights and INT8 KV cache) alongside inference FLOPs ($2N_{\text{act}}$), this work identifies the on-device MoE architectural sweet spot—moderate sparsity ($E=8$), fine-grained granularity ($g=8$), and an always-on shared expert ($s=\checkmark$)—and combines it with an end-to-end four-stage training pipeline and custom fused mobile kernels to achieve multi-fold latency speedups and superior accuracy on commodity smartphones.**

## Method

### Overall Architecture
The MobileMoE system architecture spans three integrated tiers: first, an on-device MoE scaling law that formally optimizes architectural hyper-parameters under joint DRAM memory and inference FLOP bounds; second, a complete four-stage training recipe using open-source data covering pre-training, mid-training, instruction fine-tuning, and INT4 quantization-aware training; third, a custom fused MoE execution kernel that eliminates runtime memory fragmentation on mobile CPUs, turning theoretical sparsity into real-world device speedups.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["On-Device Hardware Constraints<br/>DRAM Memory Budget M + Compute Limit F"] --> B["On-Device MoE Scaling Law & Sweet Spot Derivation<br/>E=8 Moderate Sparsity + g=8 Fine Granularity + Shared Expert"]
    B --> C["Four-Stage End-to-End Training Recipe<br/>Pre-training PT → Mid-training MT → Supervised SFT → INT4 QAT"]
    C --> D["Custom Mobile Fused MoE Inference Operator<br/>Counting Sort Permutation + Grouped GEMM + Fused INT4/INT8 Pipeline"]
    D --> E["Flagship Smartphone Deployment<br/>Snapdragon 8 Elite / Apple A18 Pro Real-Device Profiling"]
```

### Key Designs

**1. On-device MoE scaling law: solving the architectural sweet spot under joint memory and compute limits**

Standard server-scale MoE scaling laws optimize loss given training FLOPs, completely ignoring hardware-specific memory caps. MobileMoE formulates a generalized on-device MoE scaling law characterizing model loss as a joint function of active parameters $N_{\text{act}}$, token budget $D$, transformed expert count $\hat{E}$, and architectural parameters $x$:
$$\mathcal{L}(N_{\text{act}},D,\hat{E},x)=A_{x}\hat{E}^{\delta_{x}}N_{\text{act}}^{\alpha_{x}+\gamma_{x}\ln\hat{E}}+B_{x}\hat{E}^{\omega_{x}}D^{\beta_{x}+\zeta_{x}\ln\hat{E}}+c_{x}$$
subject to inference compute $F_{\text{inf}}=2N_{\text{act}}$ and a realistic device DRAM proxy function $\mathcal{M}(N_{\text{total}}, T) = \frac{b_w}{8}N_{\text{total}} + \frac{b_{\text{kv}}}{8}\cdot 2T n_l n_{\text{kv}} d_h \le M$. Controlled parametric fits and ablation sweeps yield three crucial design conclusions:
- **Model sparsity ($E$)**: At fixed active parameters, scaling expert count to $E=8$ provides the optimal Pareto trade-off between loss reduction and memory overhead; $E \ge 16$ exhibits diminishing returns, while $E=32$ incurs regression and breaches the 5GB mobile DRAM budget;
- **Expert granularity ($g$)**: Dividing each expert into $g$ sub-experts preserves total and active parameters while dramatically increasing routing path combinatorics; sweeping $g \in \{1,2,4,8,16\}$ identifies $g=8$ (64 fine-grained experts, top-8 routing) as compute- and step-time-optimal ($g=16$ adds 50% wall-clock latency with negligible loss improvement);
- **Shared expert ($s$)**: Replacing 4 routed experts with an always-on shared expert (preserving $N_{\text{act}}$ and $N_{\text{total}}$) captures common linguistic representations across tokens, enhancing training throughput and reducing final loss. This yields MobileMoE-S/M/L (0.3B/0.5B/0.9B active and 1.3B/2.8B/5.3B total parameters).

**2. Four-stage training recipe balancing routing stability and throughput**

To train sub-billion active MoE models stably without parameter collapse or operator overhead, MobileMoE introduces a robust four-stage pipeline:
- **Pre-training (PT, ~6T tokens)**: Trains on open-source corpora with a web-heavy mix (>60%) plus specialized domains. To ensure expert load balance without degrading main task representations, it employs **auxiliary-loss-free balancing** (updating expert bias with rate $\lambda_{\text{lb}}=10^{-3}$) alongside router $z$-loss regularization ($\lambda_z=10^{-4}$) and independent sigmoid gating. To accelerate small fine-grained FFNs, it adopts drop-and-pad token dispatching (capacity factor 1.5) to batch all experts into a single Grouped GEMM kernel with expert parallelism ($\text{EP}=4$);
- **Mid-training (MT, ~500B tokens)**: Extends context from 2k to 8k tokens while shifting the data distribution from web text (62% down to 8.5%) toward domain-specific knowledge (32.2%), code (22.1%), and math (21.2%), sharpening expert specialization;
- **Supervised fine-tuning (SFT, >80M samples)**: Fine-tunes on 28 diverse instruction datasets at 8k context. It switches to **dropless token dispatching**, preventing the loss of critical tokens in structured instruction-response pairs;
- **Quantization-aware training (QAT, INT4 precision)**: Applies symmetric group-wise INT4 weight quantization (group size 32) and INT8 dynamic activations. Critically, **the MoE router is kept in FP32 precision throughout QAT**, adding negligible memory overhead (~0.5%) while preserving routing stability against low-bit quantization noise.

**3. Custom contiguous reordering and fully fused MoE mobile kernel**

Mobile CPU runtimes like XNNPACK lack native fused MoE feed-forward operators. MobileMoE implements a custom ExecuTorch operator guided by two principles:
- **Transforming sparse dispatch into dense batch GEMMs**: Tokens are reordered via a lightweight counting sort on their assigned expert IDs, making all tokens assigned to a specific expert contiguous in memory so that each expert's computation can be executed as a batched dense INT4 GEMM;
- **Full layer-level operator fusion**: Top-$k$ selection, token dispatch, per-expert gate and up projections, SwiGLU activation, down projection, and weighted-scatter unpermute are fused into a single unified kernel invocation, completely eliminating kernel launch latency and redundant memory traffic for activation re-quantization.

### Loss & Training
Pre-training and mid-training optimize standard next-token cross-entropy augmented with router $z$-loss regularization to prevent logit explosion:
$$\mathcal{L}_{z} = \lambda_z \frac{1}{B \cdot T} \sum_{t=1}^{BT} \ln^2 \left( \sum_{i=1}^{E} e^{z_i(t)} \right)$$
where $\lambda_z=10^{-4}$. Load balancing is achieved by dynamically updating gating bias $b_i \leftarrow b_i + \lambda_{\text{lb}} \cdot (\bar{f} - f_i)$ rather than backpropagating auxiliary loss gradients. During QAT, weights are updated using a differentiable pseudo-quantization function:
$$\tilde{\mathbf{W}}_g = s_g \cdot \text{clamp} \left( \left\lfloor \frac{\mathbf{W}_g}{s_g} \right\rceil, -8, 7 \right), \quad s_g = \frac{2 \max(|\mathbf{W}_g|)}{15}$$
guaranteeing minimal accuracy degradation under 4-bit weight compression.

## Key Experimental Results

### Main Results
Across 14 foundational benchmarks spanning commonsense, knowledge, science, reading, and reasoning, MobileMoE base models demonstrate substantial performance advantages over dense and MoE baselines:

| Model | Type | Active / Total Params | MMLU (5-shot) | GSM8K (8-shot) | HellaSwag | DROP (3-shot) | 14-Benchmark Avg |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Gemma 3 270M** | Dense | 270M / 270M | 26.7 | 1.8 | 41.4 | 14.2 | 33.5 |
| **SmolLM2 360M** | Dense | 362M / 362M | 25.2 | 5.3 | 56.5 | 17.9 | 39.3 |
| **MobileMoE-S (Base)** | MoE | **272M / 1.3B** | **43.7** | **36.2** | **58.9** | **39.0** | **46.5** |
| **Qwen3.5 0.8B** | Dense | 749M / 749M | 48.2 | 44.1 | 54.9 | 39.6 | 46.4 |
| **MobileLLM-Pro** | Dense | 1.1B / 1.1B | 32.3 | 6.6 | 66.2 | 22.5 | 47.0 |
| **Llama 3.2 1B** | Dense | 1.2B / 1.2B | 31.4 | 7.3 | 64.2 | 27.9 | 42.5 |
| **OLMoE-1B-7B (Base)**| MoE | 1.3B / 6.9B | 52.6 | 12.3 | 77.0 | 29.8 | 52.4 |
| **MobileMoE-M (Base)** | MoE | **528M / 2.8B** | **54.7** | **51.6** | **68.3** | **58.5** | **55.4** |
| **Qwen3.5 2B** | Dense | 1.9B / 1.9B | 54.1 | 65.3 | 65.9 | 53.6 | 53.3 |
| **MobileMoE-L (Base)** | MoE | **922M / 5.3B** | **59.6** | **55.7** | **74.6** | **64.7** | **59.8** |

After instruction SFT, MobileMoE-L achieves an average benchmark score of **60.1%** with GSM8K reaching **77.6%**, outperforming the larger MoE baseline OLMoE-1B-7B (SFT Avg 55.6%) despite using 30% fewer active and 23% fewer total parameters, while beating it significantly on code (HumanEval 65.2% vs 36.0%) and math (MATH-500 32.2% vs 8.4%).

### Ablation Study & On-Device Profiling
On a Samsung Galaxy S25 smartphone (Snapdragon 8 Elite, 4 CPU threads) evaluated on real multi-domain prompts under INT4 QAT precision, MobileMoE demonstrates significant runtime benefits over the dense on-device baseline MobileLLM-Pro:

| Model | INT4 Weight Mem | 14-Benchmark Avg (QAT) | Prefill TTFT (1k input) | Decode Rate (1k input) | Peak RSS (1k input) | Peak RSS (8k input) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MobileLLM-Pro** | 0.55 GB | 45.5% | 4.26 s | 45.8 tok/s | 0.98 GB | 1.91 GB |
| **MobileMoE-S** | 0.68 GB | 44.0% | **2.01 s (2.1x speedup)** | **112.0 tok/s (2.4x speedup)** | 1.02 GB | **1.49 GB (-22% memory)**|
| **MobileMoE-M** | 1.48 GB | 52.5% (+7.0) | 4.32 s (parity) | 64.6 tok/s (1.4x speedup) | 2.12 GB | 2.77 GB |
| **MobileMoE-L** | 2.75 GB | 57.8% (+12.3)| 8.99 s | 36.6 tok/s | 3.87 GB | 4.71 GB (< 5GB budget) |

### Key Findings
- **Simultaneous compute and memory efficiency**: At comparable INT4 weight footprints, MobileMoE-S delivers 1.8–3.8x faster prefill and 2.2–3.4x faster decode across smartphones; furthermore, at 8k context, it uses 22% less peak RAM than MobileLLM-Pro due to fewer transformer layers and a smaller KV cache.
- **Real-prompt benchmarking is critical for MoE**: Dummy prompts with repeated tokens activate only a tiny subset of experts, underestimating peak memory consumption by 1.2–2.1x compared to diverse real-world prompts.
- **Dropless SFT is indispensable for reasoning**: While drop-and-pad is critical for pre-training throughput, switching to dropless dispatch during SFT is essential to prevent token distortion in multi-step math and coding problems.

## Highlights & Insights
- **First joint compute-memory scaling law for edge MoE**: Formalizes the physical constraints of mobile DRAM into scaling laws, uncovering the structural sweet spot of sub-billion MoE architectures.
- **Hardware-software co-design bridges the last mile**: Counting sort-based token contiguous rearrangement converts fragmented MoE sparse computations into dense grouped matrix multiplications, turning theoretical FLOP savings into measured wall-clock speedups.
- **Fully open-source reproducible pipeline**: From data mixtures (PT, MT, SFT) to training stability configurations (aux-loss-free balancing, FP32 router retention during QAT), the paper provides a complete blueprint for future edge AI architectures.

## Limitations & Future Work
- **Lack of specialized edge NPU integration**: The custom kernels currently target mobile CPUs (Snapdragon 8 Elite, Apple A18 Pro); compiling dynamic MoE routing logic for edge NPUs (Qualcomm Hexagon, Apple ANE) remains an open challenge.
- **Absence of RL-based test-time reasoning**: The models have not yet been trained with reinforcement learning or long-thought reasoning paths (e.g., GRPO/R1-style), trailing reasoning-specialized models like Qwen3.5 on complex multi-step reasoning.

## Related Work & Insights
- **vs MobileLLM / MobileLLM-Pro**: Prior mobile models relied exclusively on deep-and-thin dense architectures, where capacity expansion inherently scaled inference latency; MobileMoE proves sparse routing decouples capacity from per-token runtime cost.
- **vs OLMoE-1B-7B**: OLMoE omitted shared experts and deployed coarse experts at a 6.9B total parameter scale; MobileMoE demonstrates that combining fine-grained granularity with an always-on shared expert achieves superior accuracy with up to 60% fewer total parameters.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ (Formulates the first on-device MoE scaling law and shatters the assumption that edge models must be dense)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (14 foundational and 8 frontier benchmarks, validated by dual-smartphone hardware profiling)
- Writing Quality: ⭐⭐⭐⭐⭐ (Clear, rigorous mathematical formulations and compelling empirical analyses)
- Value: ⭐⭐⭐⭐⭐ (Establishes a practical, reproducible paradigm for on-device generative AI)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Load Balancing Mixture of Experts with Similarity Preserving Routers](load_balancing_mixture_of_experts_with_similarity_preserving_routers.md)
- [\[NeurIPS 2026\] Routers Learn the Geometry of Their Experts: Geometric Coupling in Sparse Mixture-of-Experts](routers_learn_the_geometry_of_their_experts_geometric_coupling_in_sparse_mixture.md)
- [\[NeurIPS 2026\] Emo: Pretraining Mixture of Experts for Emergent Modularity](emo_pretraining_mixture_of_experts_for_emergent_modularity.md)
- [\[NeurIPS 2026\] UniVer: A Unified Perspective for Multi-step and Multi-draft Speculative Decoding](https://en.papernotes.org/NeurIPS2026/llm_efficiency/univer_a_unified_perspective_for_multi-step_and_multi-draft_speculative_decoding/)
- [\[NeurIPS 2026\] DepthGraft: Structural Regularization through Hierarchical Cross-Layer KV Reconstruction](https://en.papernotes.org/NeurIPS2026/llm_efficiency/depthgraft_structural_regularization_through_hierarchical_cross_layer_kv_rec/)

</div>

<!-- RELATED:END -->

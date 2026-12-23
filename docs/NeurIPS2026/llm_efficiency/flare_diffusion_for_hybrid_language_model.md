---
title: "FLARE: Diffusion for Hybrid Language Model"
date: 2026-10-30
content_hash: 853264e51040f01d
description: "FLARE is the first systematic conversion framework that adapts hybrid-attention (Softmax + linear attention) autoregressive LLMs into high-throughput diffusion language models (dLLMs). It diagnoses AR-to-dLLM transfer degradation, introduces a token-balanced two-stream objective with hardware-aware state scheduling kernels, and unifies AR speculative verification and diffusion parallel denoising in a single checkpoint."
tags:
  - dLLM
  - Hybrid Attention
  - Gated DeltaNet
  - Speculative Decoding
  - Efficient Inference
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_efficiency/flare_diffusion_for_hybrid_language_model/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_efficiency/flare_diffusion_for_hybrid_language_model/) for clean math rendering, diagrams, and cross-venue search.

# FLARE: Diffusion for Hybrid Language Model

**Conference**: NeurIPS 2026  
**arXiv**: [2606.01774](https://arxiv.org/abs/2606.01774)  
**Code**: [https://github.com/yuchen-zhu-zyc/FLARE](https://github.com/yuchen-zhu-zyc/FLARE)  
**Area**: LLM Efficiency  
**Keywords**: diffusion language models, hybrid attention architecture, Gated DeltaNet, state scheduling, speculative decoding  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_efficiency/flare_diffusion_for_hybrid_language_model/](https://en.papernotes.org/NeurIPS2026/llm_efficiency/flare_diffusion_for_hybrid_language_model/)  

## TL;DR

FLARE presents the first diffusion conversion framework tailored for hybrid-attention (Softmax + Gated DeltaNet linear attention) LLMs, combining a token-balanced clean/noisy dual-stream objective, register-level hardware state scheduling kernels, and a unified serving engine to retain Qwen3.5 capabilities across 2B/4B/9B scales with only 10B transfer tokens while boosting single-GPU serving throughput up to 4.8x over open-source dLLM baselines.

## Background & Motivation

Autoregressive (AR) large language models have achieved widespread practical adoption across general-purpose reasoning and complex tool use, but their strictly sequential decoding remains a fundamental bottleneck for real-time and low-latency deployment. Efforts to improve serving efficiency have historically evolved along two independent axes: architectural efficiency, which replaces or augments standard softmax attention with linear-attention recurrent states (e.g., Gated DeltaNet, Mamba, MiniMax, Qwen3.5) to bound KV cache memory and per-step computation; and algorithmic efficiency, which replaces next-token generation with diffusion language models (dLLMs) that iteratively denoise multiple token positions in parallel within a block.

However, joining these two complementary efficiency avenues has proven remarkably difficult. On the algorithmic side, previous AR-to-dLLM conversion recipes suffer from steep capability degradation—especially on multi-step reasoning and code generation—and prior work has not disentangled whether this drop stems from the training objective, attention visibility masks, or transfer data composition. On the architectural side, modern hybrid backbones interleave softmax attention with recurrent-state layers. Unlike standard Transformers where arbitrary visibility patterns can be imposed through dense 2D attention masks, recurrent memory (such as Gated DeltaNet's state $S_t$) and 1D causal short convolutions encode visibility directly into the sequential recurrence trajectory. Naively materializing boundary states across blocks creates an $O(L/B)$ memory explosion and severe kernel launch overheads.

To resolve this dilemma, this paper conducts a full-stack investigation spanning data diagnostics, objective formulation, hardware-aware kernel design, and unified serving systems. Controlled ablations reveal that transfer data quality and distribution alignment dominate capability retention over minor loss or mask tweaks. **Core idea: construct a token-balanced dual-stream training objective uniting causal next-token prediction and complementary noisy-block denoising, resolve linear-attention recurrence inheritance through register-level strided state reconstruction kernels, and natively support both parallel diffusion denoising and causal speculative verification from a single checkpoint.**

## Method

### Overall Architecture

The end-to-end FLARE pipeline encompasses document packing, dual-stream forward execution, hybrid-attention state scheduling, and a unified serving runtime. During training, input sequences are packed into fixed budgets where prompt tokens provide causal context, and assistant response tokens are partitioned into blocks of size $B$ (default $B=4$). The model executes two concurrent supervision paths: a causal clean stream that computes standard next-token log-likelihood ($L_{\mathrm{AR}}$), and a block-bidirectional noisy stream that predicts disjoint subsets from complementary masked views $\mathcal{M}_b$ and $\mathcal{M}_b^c$ ($L_{\mathrm{diff}}$). In softmax layers, visibility is enforced through a document-isolated attention mask, while in linear-attention layers, specialized GPU kernels reconstruct intermediate boundary states so that each noisy block precisely inherits preceding clean context without cross-document leakage. At inference time, the same checkpoint serves both confidence-based block iterative denoising (Diffusion-Trust) and causal speculative verification (AR-Trust).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Samples<br/>Document Packing & Block Partitioning"] --> B["Token-Balanced Clean/Noisy Dual-Stream Supervision<br/>Causal Clean Stream & Complementary Dual-View Noisy Stream"]
    B --> C["Hybrid-Attention State Scheduling Kernels<br/>In-Register Clean State Boundary Reconstruction"]
    C --> D["Hardware-Aware Forward & Backward Execution<br/>GDR Dual-Stream Fusion & ShortConv Anti-Leakage"]
    D --> E{"Unified Inference & Serving Engine"}
    E -->|Diffusion-Trust| F["Parallel Block Iterative Denoising<br/>Confidence Threshold Commitment & Causal Replay"]
    E -->|AR-Trust| G["Autoregressive Speculative Verification<br/>Parallel Draft Proposals & Clean-Stream Exact Checks"]
```

### Key Designs

**1. Token-Balanced Clean/Noisy Dual-Stream Objective: Preserving Causal Semantics Alongside Diffusion Denoising**

Directly converting an AR model via pure block-diffusion objectives causes catastrophic forgetting of causal next-token priors. FLARE introduces a token-balanced dual-stream objective that simultaneously supervises causal generation and diffusion denoising. Given sequence blocks $b=1,\ldots,K$ of size $B$, random masking partitions each block into two disjoint sets $\mathcal{M}_b$ and $\mathcal{M}_b^c$, yielding two noisy views $\tilde{\mathbf{x}}_b$ and $\tilde{\mathbf{x}}_b^c$. The objective combines full-sequence causal log-likelihood with block-level denoising log-likelihood:

$$\mathcal{L}_{\mathrm{FLARE}}(\theta) = \mathcal{L}_{\mathrm{AR}}(\theta) + \mathcal{L}_{\mathrm{diff}}(\theta) = \sum_{\ell=1}^L \log p_\theta(x^\ell \mid \mathbf{x}^{<\ell}) + \sum_{b=1}^K \left[ \sum_{\ell \in \mathcal{M}_b} \log p_\theta(x^\ell \mid \tilde{\mathbf{x}}_b, \mathbf{x}^{<b}) + \sum_{\ell \in \mathcal{M}_b^c} \log p_\theta(x^\ell \mid \tilde{\mathbf{x}}_b^c, \mathbf{x}^{<b}) \right]$$

Because $\mathcal{M}_b \cup \mathcal{M}_b^c$ completely partitions each block without overlap, every token receives exactly one AR next-token supervisory signal and one diffusion denoising signal at unit weight. Furthermore, a leftward logit shift is applied to the noisy stream, aligning diffusion logits with actual token positions to avoid wasting model capacity on boundary predictions.

**2. Hybrid-Attention State Scheduling Kernels: Register-Level Reconstruction Eliminating Memory Blowup**

In hybrid architectures like Qwen3.5, Gated DeltaNet (GDN) layers update recurrent memory via $\mathbf{S}_t = \alpha_t(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top$. To enforce that noisy block $b$ accesses preceding clean context while remaining bidirectional within the block, the noisy recurrence must be initialized from clean boundary state $\tilde{\mathbf{S}}_{e(b-1)} := \mathbf{S}_{e(b-1)}$, with all block tokens reading from block-end state $\tilde{\mathbf{o}}_\ell = \tilde{\mathbf{S}}_{e(b)}^\top \tilde{\mathbf{q}}_\ell / \sqrt{d_k}$. A naive Chunk-then-Refine approach (Route I) writes all $L/B$ boundary states to High Bandwidth Memory (HBM), causing catastrophic memory explosion at small block sizes ($B=4$). FLARE develops a fused two-stream kernel (Route II): it stores only strided checkpoints spaced by stride $S$, reconstructs intermediate boundary states inside GPU registers on the fly, and directly injects block-level gradients into the clean recurrent chain during backward passes. At $B=1$, Route II slashes peak memory from 18.14 GiB to 0.45 GiB and achieves 24.81% training MFU, matching and slightly exceeding the pure-AR baseline (24.04%).

**3. ShortConv Anti-Leakage Guards and Document-Packed Boundary Isolation: Eliminating Cross-Document Leakage**

Hybrid layers prep sequence inputs using a width-$W$ ($W=4$) 1D causal ShortConv. At noisy block boundaries, naive convolution windows would mistakenly read preceding noisy tokens rather than clean context. FLARE designs a custom Triton ShortConv kernel that dynamically branches: lag offsets crossing block start $\ell_{\mathrm{blk}}$ fetch clean inputs $x^{\mathrm{c}}$, whereas in-block lags fetch noisy inputs $\tilde{x}$. For document packing, all sample boundaries are aligned with block size $B$, and `cu_seqlens`-aware guards ensure that the first block of each document resets the noisy initial state to zero while zeroing ShortConv reads crossing document edges, guaranteeing exact mathematical equivalence to single-sample training without padding waste.

**4. Unified Serving Engine with Cache-and-Scatter: Dual Decoding Regimes from One Checkpoint**

FLARE incorporates an SGLang-based serving system supporting two distinct decoding modes without modifying model weights. Under **Diffusion-Trust**, the model performs multi-step parallel block denoising; intermediate denoising forwards do not overwrite the live causal state pool, and only upon block finalization (reaching confidence threshold $\gamma_s$) is a single causal replay forward executed to commit valid states. Under **AR-Trust**, the noisy stream acts as a speculative drafter while the clean stream verifies proposals left-to-right. When partial acceptance occurs (accepting $r < K$ draft tokens), traditional recurrent architectures require re-evaluating accepted tokens through matrix multiplications. FLARE introduces **Cache-and-Scatter**: the verify kernel records intermediate states across all $K$ positions into a memory buffer during the verify forward epilogue, and a single fused Triton kernel scatters state slice $\mathbf{S}^{(r)}$ to the active state pool, achieving zero-compute instant state rewind.

## Key Experimental Results

### Main Results

FLARE-9B was evaluated across 12 benchmarks spanning mathematical reasoning, broad knowledge, instruction following, and code synthesis, comparing against leading open-source diffusion models (LLaDA family, SDAR) and commercial systems (Mercury-2).

| Benchmark | Area | Mercury-2 (API) | SDAR-30B-A3B (MoE) | LLaDA-2.1-flash (100B-A5B) | FLARE-9B (Diffusion-Trust) | FLARE-9B (AR-Trust) | Qwen3.5-9B (Source AR Reference) |
|---|---|---|---|---|---|---|---|
| **ARC-C** | Reasoning | — | 93.20 | — | 95.65 | **96.33** | 97.70 |
| **MMLU** | General Knowledge | — | 82.80 | — | 80.75 | **84.80** | 88.21 |
| **MMLU-Pro** | Complex Knowledge | — | 61.50 | 75.31 | 74.73 | **77.39** | 81.39 |
| **GPQA-D** | Expert Reasoning | 73.00 | 36.70 | 66.67 | 64.65 | **71.21** | 80.30 |
| **IFEval** | Instruction Following | — | 60.60 | 83.36 | 63.22 | **71.35** | 91.31 |
| **GSM8K** | Grade Math | 90.62 | 91.40 | — | 93.10 | **93.33** | 89.16 |
| **MATH-500** | Competition Math | 81.00 | 77.80 | — | 93.60 | **95.20** | 96.60 |
| **AIME-24** | Olympiad Math | 51.10 | 16.70 | — | 60.00 | **63.33** | 65.56 |
| **AIME-25** | Olympiad Math | — | 10.80 | 63.33 | 53.33 | **54.44** | 60.00 |
| **HumanEval** | Code Synthesis | — | 87.20 | — | 82.32* | **92.07** | 95.12 |
| **MBPP** | Code Synthesis | — | 71.60 | — | 82.10* | **91.05** | 89.11 |
| **LCB v6** | Competitive Code | 67.30 | 21.70 | 44.05 | 5.71* | **49.71** | 49.71 |

*(Note: Diffusion-Trust results on strict code evaluation suffer from syntactic brittleness under block commitment; entries marked with * should be interpreted conservatively)*

Across smaller parameter scales (2B and 4B), FLARE similarly outperforms parameter-matched or larger baselines: FLARE-2B scores 84.40% on MATH-500 (vs. 63.20% for SDAR-1.7B) and 31.11% on AIME-24 (vs. 10.00% for SDAR-1.7B); FLARE-4B achieves 94.20% on MATH-500, outstripping the 30B MoE baseline SDAR-30B-A3B (77.80%).

### Ablation Study

Controlled ablations on Qwen3-1.7B with Long-CoT data isolate the individual impact of each algorithmic component:

| Configuration | Math + Reasoning (5-task avg) | Knowledge + IF (3-task avg) | Code (3-task avg) | Description |
|---|---|---|---|---|
| **(a) AR-SFT Baseline** | 51.93 | 57.29 | 54.81 | Standard AR next-token fine-tuning reference |
| **(b) Pure Block Diffusion** | 40.98 | 31.29 | 26.47 | Without clean stream; catastrophic collapse (-21.8 avg) |
| **(c) + Causal Context Mask** | 43.09 | 48.42 | 49.19 | Restoring causal clean context visibility (+14.0 avg) |
| **(d) + Clean NTP Loss** | 52.70 | 54.53 | 51.41 | Anchoring AR semantics; full math recovery |
| **(e) + Logit Shift (FLARE)** | 51.00 | 56.91 | 51.93 | Aligning diffusion outputs with token positions |

Data mixture experiments demonstrate that Mix 4 (Long-CoT + Math + IF) provides the most robust multi-domain retention, whereas omitting long-CoT traces (Mix 2) causes sharp degradations in coding capability.

Single-GPU concurrent serving benchmarks (1×A100-80GB, concurrency $C=8$, max output 2048) demonstrate:
- **GSM8K Throughput**: FLARE-2B reaches **2,087.0 tokens/s**, delivering **2.17x** over LLaDA-2.1-mini (963.0 tokens/s) and **4.76x** over SDAR-1.7B (438.3 tokens/s).
- **GPQA-D Throughput**: FLARE-2B achieves **1,440.8 tokens/s**, representing a **3.59x** speedup over LLaDA-2.1-mini (401.2 tokens/s).

### Key Findings

- **Transfer data quality dominates capability retention**: While loss and mask formulations are necessary structural prerequisites, once the clean/noisy loss is aligned, remaining performance variances are determined primarily by data distribution. AR-SFT serves as an accurate, low-cost proxy for screening transfer data mixtures.
- **Bimodal hardware efficiency across block regimes**: In small block regimes necessary for diffusion ($B=1$ or $B=4$), Route II's in-register state reconstruction is essential (raising MFU from 13.8% to 24.8%). At large block sizes ($B \ge 16$), Route I re-emerges as competitive due to tensor-core saturation on chunk-level GEMMs.
- **Syntactic brittleness in diffusion code generation**: Diffusion-Trust exhibits pronounced performance gaps on code benchmarks compared to AR-Trust (e.g., LCBv6 5.71% vs. 49.71%), because parallel block commitment lacks strict left-to-right syntactic verification and is easily broken by minor indentation or bracket mismatches.

## Highlights & Insights

- **Hardware-algorithm co-design for state rewind**: Solving speculative decoding state rewind in linear attention via Cache-and-Scatter bypasses expensive layer-wise recomputation, enabling zero-compute state updates through a single Triton scatter call.
- **Unifying two decoding regimes in one checkpoint**: FLARE eliminates the dichotomy between autoregression and diffusion. Practitioners can deploy AR-Trust for precision-critical code tasks and switch to Diffusion-Trust for maximum throughput on open-ended generation.
- **Low-cost data screening proxy**: Pre-screening transfer datasets using standard AR-SFT reliably predicts post-conversion dLLM performance, substantially cutting training exploration costs.

## Limitations & Future Work

- **2x Compute and Memory Overhead**: Concatenating clean and noisy views creates a $2L$ effective sequence length, doubling per-step FLOPs. Future research should pursue single-stream architectures that unify clean and noisy supervision in a single forward pass.
- **Distribution Shift from Source Seed**: Continued SFT on external teacher traces causes subtle distribution drift from original Qwen3.5 checkpoints, particularly on instruction following. Aligning transfer corpora more closely with source teacher styles remains open.
- **Scale and Reinforcement Learning**: FLARE is validated on dense models up to 9B parameters. Scaling to MoE architectures and designing ELBO surrogate objectives for post-training reinforcement learning (RL) represent critical next milestones.

## Related Work & Insights

- **vs. SDAR / BD3-LM**: Conventional block-diffusion approaches omit causal clean stream supervision or rely solely on noisy prediction, leading to severe reasoning degradation; FLARE’s token-balanced dual-stream supervision fully preserves the seed model’s causal generative power.
- **vs. I-DLM / TiDAR**: TiDAR omits logit shifts and fails to support hybrid recurrence; I-DLM enforces deterministic all-mask schedules, preventing genuine diffusion-confidence decoding. FLARE supports both random and deterministic masks while fully integrating hybrid attention.
- **vs. LLaDA**: LLaDA trains large-scale dLLMs from scratch or under heavy pretraining budgets on full attention backbones; FLARE achieves higher serving throughput by converting hybrid-attention models using only 10B transfer tokens.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ First framework successfully uniting diffusion generation with hybrid linear/softmax attention via deep hardware-kernel co-design.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across data ablations, kernel microbenchmarks, 12 academic tasks, and high-concurrency serving throughput.
- Writing Quality: ⭐⭐⭐⭐⭐ Exemplary clarity in diagnosing transfer degradation mechanisms and explaining recurrent state scheduling mathematics.
- Value: ⭐⭐⭐⭐⭐ Provides an efficient, practical blueprint for low-latency LLM serving combining architectural and algorithmic parallelisms.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] FlashDLM: Accelerating Diffusion Language Model Inference via Efficient KV Caching and Guided Diffusion](../../ICLR2026/llm_efficiency/flashdlm_accelerating_diffusion_language_model_inference_via_efficient_kv_cachin.md)
- [\[ICML 2026\] Diffusion Language Model Parallel Decoding via Product-of-Experts Bridge](../../ICML2026/llm_efficiency/diffusion_language_model_parallel_decoding_via_product-of-experts_bridge.md)
- [\[ICLR 2026\] ReFusion: A Diffusion Large Language Model with Parallel Autoregressive Decoding](../../ICLR2026/llm_efficiency/refusion_a_diffusion_large_language_model_with_parallel_autoregressive_decoding.md)
- [\[NeurIPS 2026\] SimSD: Simple Speculative Decoding in Diffusion Language Models](https://en.papernotes.org/NeurIPS2026/llm_efficiency/simsd_simple_speculative_decoding_in_diffusion_language_models/)
- [\[ICML 2026\] TEAM: Temporal-Spatial Consistency Guided Expert Activation for MoE Diffusion Language Model Acceleration](../../ICML2026/llm_efficiency/team_temporal-spatial_consistency_guided_expert_activation_for_moe_diffusion_lan.md)

</div>

<!-- RELATED:END -->

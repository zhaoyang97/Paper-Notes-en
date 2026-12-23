---
title: >-
  [Paper Note] Disaggregated Quantization: Specializing LLM Prefill and Decode
description: >-
  [ICLR 2027][Model Compression][Disaggregated Quantization] Disaggregated Quantization specializes numeric formats, weights, and SSD-streamed storage separately for compute-bound prefill and memory-bound decode, boosting 1-4-bit LLM accuracy and achieving up to 1.78x TTFT speedup with zero extra device weight memory.
tags:
  - ICLR 2027
  - Model Compression
  - Disaggregated Quantization
  - LLM Quantization
  - KV Cache
date: 2026-12-19
content_hash: 0a8500d7c1546745
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/disaggregated_quantization_specializing_llm_prefill_and_decode/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/disaggregated_quantization_specializing_llm_prefill_and_decode/) for clean math rendering, diagrams, and cross-venue search.

# Disaggregated Quantization: Specializing LLM Prefill and Decode

**Conference**: ICLR 2027  
**arXiv**: [2609.26333](https://arxiv.org/abs/2609.26333)  
**OpenReview**: [https://openreview.net/forum?id=pBIUl16cPA](https://openreview.net/forum?id=pBIUl16cPA)  
**Area**: Model Compression  
**Keywords**: Model Quantization, Disaggregated Inference, NVFP4, Weight Offloading, Quantization-Aware Distillation  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/disaggregated_quantization_specializing_llm_prefill_and_decode/](https://en.papernotes.org/ICLR2027/model_compression/disaggregated_quantization_specializing_llm_prefill_and_decode/)  

## TL;DR
This paper introduces Disaggregated Quantization (DQ), a phase-aware quantization framework that specializes compute formats, weights, and storage residency independently for compute-bound prefill and memory-bound decode, substantially improving 1–4-bit accuracy while delivering up to 1.78x TTFT speedup with zero extra device weight memory via SSD streaming.

## Background & Motivation
In modern instruction-following and reasoning deployments, decoder-only LLMs split into two fundamentally different inference workloads: prefill processes the entire prompt in parallel to populate the KV cache and is largely compute-bound, whereas single-user autoregressive decode generates one token at a time and is heavily memory-bandwidth-bound. Although production serving stacks already exploit this split via disaggregated serving—placing prefill and decode on separate accelerators connected by KV cache transfer—quantization pipelines still apply a single uniform format across both phases.

Forcing one quantization scheme onto both stages creates a sharp accuracy–efficiency tension. Hardware-native low-precision formats such as W4A4 NVFP4 accelerate prefill GEMMs, yet quantizing activations during decode hurts reasoning quality disproportionately (the authors show decode-only NVFP4 quantization causes 2–4x the accuracy drop of prefill-only quantization on decode-heavy benchmarks, and up to 7x on Gemma3-1B) while slightly slowing down memory-bound decode due to activation quantization overhead. Conversely, ultra-compact weight-only formats (1–3-bit LUT or GGUF encodings) slash decode memory traffic but forfeit hardware-accelerated prefill and degrade prompt representations on long-context tasks.

Because prefill and decode already communicate solely through the prompt KV cache, there is no reason to bind them to the same numeric format, the same linear weights, or even the same storage tier. **Core idea: introduce Disaggregated Quantization (DQ), using the SFT assistant mask in quantization-aware distillation to route prompt and response tokens through specialized prefill and decode pathways across three progressive levels—format disaggregation, full weight disaggregation (including standalone prefillers for frozen decoders), and offloaded disaggregated prefill (ODP) streamed from SSD.**

## Method

### Overall Architecture
DQ preserves the pretrained attention architecture and KV cache geometry verbatim, specializing only the linear layer computation formats, weight copies, and device residency across the two inference phases. During training, Quantization-Aware Distillation with Disaggregation (QADD) reuses the SFT label mask to route prompt tokens through the prefill pathway and assistant tokens through the decode pathway in a single forward–backward pass toward a shared response objective. At deployment, practitioners choose along a cost–capacity ladder: shared-weight format disaggregation, dual-weight full disaggregation (or standalone prefillers for black-box decoders), and SSD-streamed ODP for single-device serving without extra weight memory.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Sequence + SFT Assistant Mask"] --> B["Quantization-Aware Distillation with Disaggregation<br/>Mask-routed prefill & decode pathways"]
    B -->|Shared master weights| C["Format-Disaggregated Quantization<br/>NVFP4 prefill + weight-only decode"]
    B -->|Separate weights / frozen decoder| D["Fully-Disaggregated Quantization & Standalone Prefillers<br/>Native NVFP4 prefill weights + low-bit decode weights"]
    D -->|Zero extra device memory| E["Offloaded Disaggregated Prefill<br/>Block-wise SSD streaming overlapped with compute"]
    C --> F["Inference Output (Bridged via KV Cache)"]
    E --> F
```

### Key Designs

**1. Quantization-Aware Distillation with Disaggregation: jointly optimizing heterogeneous phase pathways in one pass**

Standard quantization-aware distillation (QAD) applies identical fake-quantization operators across the entire sequence, preventing the model from adapting to asymmetric prefill and decode representations. QADD repurposes the SFT loss mask—ordinarily used only to ignore prompt tokens in the loss—as a per-position pathway selector inside every quantized linear layer, routing ignored prompt positions through the prefill pathway and assistant positions through the decode pathway.

Even though distillation supervises only assistant targets, the causal next-token shift scores the final prompt hidden state against the first response token, and all prompt keys and values produced by the prefill pathway are attended to by downstream decode tokens. Gradients therefore flow seamlessly into prefill parameters through both the boundary prediction and the prompt KV cache, allowing shared or separate master weights to co-adapt toward the same response distribution in a single pass.

**2. Format-Disaggregated Quantization: disabling decode activation quantization for free accuracy and speed gains**

Uniform compute-quantized schemes—whether native W4A4 NVFP4 or 2–3-bit lookup-table weights dynamically autocast to NVFP4 (LUT2/LUT3)—penalize decode accuracy with activation quantization while gaining no compute speedup on bandwidth-bound matrix–vector products. Format disaggregation restricts W4A4 NVFP4 computation strictly to prefill and disables activation quantization on decode, switching decode to weight-only mixed-precision GEMV (NVFP4A16, LUT3A16, or LUT2A16).

For 2- and 3-bit weight-only decode, the authors design asymmetric, zero-including scalar lookup tables tuned to a Gaussian prior under two-level microscaling (16-element blocks with a sign-absorbing FP8-E4M3 block scale plus one FP32 per-tensor scale), costing $b+0.5$ amortized bits per weight. Custom bit-planed shared-memory LUT kernels reach 96% of theoretical weight-traffic bandwidth on DGX Spark; dropping activation quantization adds zero storage overhead, preserves full NVFP4 prefill acceleration, and speeds up decode by 2–3%.

**3. Fully-Disaggregated Quantization & Standalone Prefillers: decoupling prefill capacity from ultra-low-bit decoders**

Under shared-weight format disaggregation, prefill still operates on a re-quantized view of a 2–3-bit decode weight matrix, capping prompt representation capacity without speeding up NVFP4 GEMMs. Fully-disaggregated quantization initializes separate prefill and decode master weights from the same unquantized model and trains both jointly under QADD, yielding a native NVFP4 prefill checkpoint paired with a compact 2–3-bit weight-only decode checkpoint that communicate through an unmodified KV cache.

The authors extend this idea to arbitrary pre-existing quantized decoders—such as community GGUF checkpoints produced by vector quantization or opaque pipelines—by dequantizing and freezing the decoder in BF16 while training only a dedicated NVFP4 prefiller via QADD. Gradients backpropagate through the frozen decoder into the prefiller, aligning prefill KV representations to the black-box decoder's exact error profile without altering the decode checkpoint or requiring access to its quantization recipe.

**4. Offloaded Disaggregated Prefill: eliminating single-device memory overhead via phased SSD streaming**

While datacenter disaggregated serving naturally hosts separate instances for prefill and decode, holding a second NVFP4 checkpoint on a single local device is memory-prohibitive. ODP exploits the temporal non-overlap of the two phases: decode weights sit idle during prompt processing, and once a prefill transformer block finishes computing its activations and KV entries, its weights are no longer needed for the rest of the turn.

ODP carves out two single-block device buffers from idle decode-weight memory and streams prefill blocks sequentially from SSD through pinned host memory, overlapping the next block's transfer with the current block's GPU compute before restoring the borrowed decode slice prior to generation. Because prefill compute scales with prompt length whereas SSD checkpoint transfer is fixed, compute overtakes loading around 8K context on DGX Spark and keeps offloading overhead below 5% on Qwen 3 (and 8% on Gemma 3) at 16K+ context—achieving zero additional device weight residency.

### Loss & Training
QADD distills from a frozen BF16 teacher by minimizing forward KL divergence exclusively over assistant response tokens:

$$\mathcal{L}_{\text{QADD}} = \mathrm{KL}\!\left(p_{\text{teacher}} \,\|\, p_{\text{student}}\right)$$

Weights and activations are fake-quantized with straight-through estimation (STE) updating FP32 master weights via AdamW (constant learning rate $3\times 10^{-6}$, 100-step warmup, weight decay 0.1, gradient clipping 1.0). Core Qwen 3 (0.6B–8B) and Gemma 3 (1B–12B) runs train for ~2,450 steps on 100M tokens from Tülu 3 SFT (sequence length 2048, global batch size 64), keeping `lm_head` in BF16 across all formats. For Qwen3.8-27B standalone prefillers, QADD trains for 980 steps on 95M tokens of text-only code/math reasoning traces (`faunix/Qwen3.8-27B-Distillation-40K`, sequence limit 8192, batch size 32), while keeping embeddings, `lm_head`, and linear-attention recurrence/gate parameters shared and frozen.

## Key Experimental Results

### Main Results
Table 1 summarizes accuracy and hardware cost across Qwen 3 (mean over 0.6B/1.7B/4B/8B; latency/GB on Qwen3-8B) and Gemma 3 (mean over 1B/4B/12B; latency/GB on Gemma3-12B) on DGX Spark. Prefill speedup is measured at 16K context, decode speedup as end-to-end batch-1 per-token latency in vLLM, DH as mean accuracy on decode-heavy benchmarks (GSM8K, MATH-500, MMLU-Pro), and PH as prefill-heavy RULER accuracy across 13 tasks at 4K–32K context.

| Format | Qwen 3 Prefill | Qwen 3 Decode | Qwen3-8B GB | Qwen 3 DH / PH (%) | Gemma 3 Prefill | Gemma 3 Decode | Gemma3-12B GB | Gemma 3 DH / PH (%) |
|---|---|---|---|---|---|---|---|---|
| BF16 | 1.00x | 1.00x | 16.38 | 66.2 / 84.2 | 1.00x | 1.00x | 23.53 | 58.6 / 72.0 |
| NVFP4A16 | 1.00x | 2.93x | 6.40 | 64.7 / 82.0 | 1.00x | 3.27x | 8.07 | 55.4 / 65.9 |
| NVFP4 (uniform) | 1.49x | 2.86x | 6.40 | 61.8 / 79.8 | 1.67x | 3.18x | 8.07 | 51.9 / 64.4 |
| NVFP4 + Format disagg. | 1.49x | 2.93x | 6.40 | 63.7 / 81.1 | 1.67x | 3.27x | 8.07 | 55.0 / 64.7 |
| 3-bit weight-only | 1.00x | 3.33x | 5.53 | 61.5 / 79.8 | 1.00x | 3.44x | 6.72 | 51.6 / 64.1 |
| LUT3 (uniform) | 1.49x | 3.23x | 5.53 | 55.4 / 76.3 | 1.67x | 3.37x | 6.72 | 46.7 / 61.4 |
| LUT3 + Format disagg. | 1.49x | 3.33x | 5.53 | 59.9 / 77.2 | 1.67x | 3.44x | 6.72 | 50.4 / 62.1 |
| LUT3 + Full disagg. | 1.49x | 3.33x | 9.44 | 61.7 / 80.4 | 1.67x | 3.44x | 12.77 | 51.9 / 65.7 |
| LUT3 + ODP | 1.47x | 3.33x | 5.53 | 61.7 / 80.4 | 1.58x | 3.44x | 6.72 | 51.9 / 65.7 |
| 2-bit weight-only | 1.00x | 3.82x | 4.66 | 38.4 / 64.1 | 1.00x | 4.15x | 5.38 | 33.7 / 52.4 |
| LUT2 (uniform) | 1.49x | 3.73x | 4.66 | 34.8 / 61.3 | 1.67x | 4.03x | 5.38 | 30.8 / 50.8 |
| LUT2 + Format disagg. | 1.49x | 3.82x | 4.66 | 37.2 / 61.0 | 1.67x | 4.15x | 5.38 | 32.6 / 49.8 |
| LUT2 + Full disagg. | 1.49x | 3.82x | 8.57 | 45.5 / 76.6 | 1.67x | 4.15x | 11.43 | 38.2 / 61.3 |
| LUT2 + ODP | 1.47x | 3.82x | 4.66 | 45.5 / 76.6 | 1.58x | 4.15x | 5.38 | 38.2 / 61.3 |

For released Qwen3.8-27B GGUF decoders, training an NVFP4 prefiller without modifying the decode checkpoint lifts 1-bit `IQ1_S` accuracy from 29.04% to 61.54% (+32.50 points) on MMLU-Pro and from 24.39% to 59.65% (+35.26 points) on multimodal MMMU-Pro—more than doubling accuracy despite using a strictly text-only distillation corpus. In a custom llama.cpp integration, ODP cuts 8K-context TTFT on `IQ1_S` from 12.27s to 6.90s (1.78x speedup, ranging from 1.38x to 1.78x across 4K–32K contexts). Scaling to training-free 4-bit PTQ across eight open models up to 2.8T parameters (including Qwen3.8-2.4T, Kimi-K3-2.8T, Nemotron-3-550B, and Gemma-4-31B), format disaggregation improves point estimates in 11 of 13 model–benchmark pairs with 6 statistically significant gains ($p<0.05$) and zero significant regressions.

### Ablation Study
Table 2 evaluates prefiller–decoder interoperability on Qwen3.8-27B (%), comparing training-matched QADD NVFP4 prefillers against a shared round-to-nearest (RTN) NVFP4 PTQ prefill checkpoint and cross-bitwidth swaps.

| Frozen Decoder | Benchmark | PTQ (RTN) Prefill | QADD IQ1_S Prefill | QADD IQ1_M Prefill | QADD IQ2_XXS Prefill | Note |
|---|---|---|---|---|---|---|
| IQ1_S | MMLU-Pro | 48.39 | **61.54** | 65.02 | 62.59 | Matched QADD beats RTN by +13.1 pts |
| IQ1_M | MMLU-Pro | 68.37 | 69.62 | **72.59** | 72.85 | Matched QADD beats RTN by +4.2 pts |
| IQ2_XXS | MMLU-Pro | 76.06 | 74.27 | 77.44 | **77.93** | Matched QADD beats RTN by +1.9 pts |
| IQ1_S | MMMU-Pro | 30.29 | **59.65** | 52.60 | 47.05 | Matched QADD beats RTN by +29.4 pts; drops on mismatch |
| IQ1_M | MMMU-Pro | 52.83 | 62.49 | **62.49** | 61.50 | Matched QADD beats RTN by +9.7 pts |
| IQ2_XXS | MMMU-Pro | 66.18 | 67.11 | 66.30 | **65.90** | Gap to RTN narrows at higher bitwidth |

### Key Findings
- **Format disaggregation targets decode-heavy workloads; full disaggregation unlocks 2–3-bit regimes**: Format disaggregation raises decode-heavy accuracy by 1.9–3.1 (NVFP4), 3.7–4.5 (LUT3), and 1.8–2.5 (LUT2) points while shifting prefill-heavy scores by under 1.3 points. Adding separate prefill weights lets 2-bit full disaggregation surpass weight-only LUT2A16 by 4.5–12.5 points on both workload types while retaining 1.49x–1.67x prefill speedup.
- **Trained adaptation matters far beyond higher prefill precision at 1–2 bits**: Simply pairing `IQ1_S` with an RTN NVFP4 prefill checkpoint raises MMMU-Pro only from 24.39% to 30.29%, whereas QADD-trained prefill adds another +29.4 points to reach 59.65%, showing that the prefiller learns KV representations tailored to the ultra-low-bit decoder.
- **Diminishing returns at 3 bits and beyond-linear ablation**: Standalone NVFP4 prefillers yield massive gains at 1–2 bits but cause minor regressions (-0.6 to -2.8 points) on 3-bit GGUF checkpoints (`IQ3_S`, `Q3_K_XL`) where weight-only quality is already close to BF16. Separating non-quantized parameters (embeddings, head, norms—26% of parameters on Qwen3-0.6B) yields no discernible extra gain over linear-only disaggregation.
- **Non-monotonic impact on response length**: On MMMU-Pro, `IQ1_S` with its trained prefiller cuts mean generation length by 54.8% (14,579 to 6,582 tokens) and truncation rate from 24.57% to 4.16%, proving accuracy gains are not bought with extra decode tokens; on MMLU-Pro, however, shorter medians (-3% to -21%) are offset by longer upper tails (+5% to +63% mean length).

## Highlights & Insights
- **Zero-cost plug-in win via format disaggregation**: Simply turning off activation quantization during decode delivers statistically significant accuracy gains up to 2.8T parameters without retraining, adds no storage, and speeds up memory-bound decode by 2–3%.
- **Black-box decoder rescue with strong cross-modal transfer**: Freezing off-the-shelf GGUF checkpoints and training only an NVFP4 prefiller more than doubles 1-bit accuracy, and text-only reasoning distillation transfers robustly to multimodal visual reasoning on MMMU-Pro.
- **Turning phase separation into memory reuse (ODP)**: Rather than relying on large batches to amortize disk I/O, ODP leverages prompt length to hide fixed SSD transfer latency and borrows idle decode-weight memory for double buffering. The same streaming buffer design can be transferred directly to encoder–decoder LLMs or heterogeneous prefill–decode pairs linked by KV-cache adapters.

## Limitations & Future Work
- **Untested multi-turn and agentic KV-cache consistency**: In multi-turn conversations, retaining decode-produced KV entries for prior assistant turns may diverge from recomputing those same tokens through the prefill pathway; robustness to mixed cache policies remains open.
- **Structural limits of ODP on MoE and short prompts**: Because Mixture-of-Experts models activate only a small fraction of parameters per token, their compute-to-load ratio is too low for SSD streaming to hide transfer latency at practical context lengths; similarly, short prompts (<4K) stall on cold block loads.
- **Batch-1 focus**: Latency evaluations focus on single-user batch-1 decode and single-turn prefill; under high-concurrency batched decode where GEMMs turn compute-bound, disabling decode activation quantization may lose its speed advantage and require batch-aware format switching.

## Related Work & Insights
- **vs Mix-Quant & heterogeneous-precision serving (Lu et al., 2026; Wei et al., 2026)**: Prior phase-aware quantization accelerates prefill with low precision while keeping decode in BF16; DQ pairs hardware-native NVFP4 prefill with aggressive 1–3-bit weight-only decode to cut both prefill compute and decode memory traffic simultaneously.
- **vs SUN (Woo et al., 2026) & cross-model KV-cache transfer (Heo et al., 2026)**: SUN fine-tunes task-specific prefill modules around a frozen decoder and Heo et al. map KV caches across distinct models via linear adapters; DQ unifies shared-weight, joint dual-weight, and frozen-decoder prefiller training under QADD without changing KV cache dimensions, while adding ODP for single-device deployment.
- **vs FlexGen (Sheng et al., 2023)**: FlexGen amortizes offloaded weight transfers across large offline batches, whereas ODP targets interactive single-user serving by amortizing SSD prefill streaming over prompt length while keeping decode weights resident in device memory.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Co-designs quantization formats, separate weights, and SSD-streamed residency around the compute-bound prefill vs. memory-bound decode split in one cohesive framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 0.6B to 2.8T dense and MoE models, text and multimodal reasoning, real vLLM and llama.cpp latency measurements, and sharp interoperability and length ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clearly structured from hardware first principles through three progressive schemes, with candid discussion of failure regimes (MoE, short prompts, 3-bit ceiling, multi-turn cache drift).
- Value: ⭐⭐⭐⭐⭐ Immediately practical for both datacenter disaggregated serving and local ultra-low-bit deployment; format disaggregation is drop-in and ODP with standalone prefillers makes 1–2-bit local models genuinely usable.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Understanding the Weight Averaging Mechanism in LLM Training for Post-Training Quantization](understanding_the_weight_averaging_mechanism_in_llm_training_for_post-training_q.md)
- [\[ICLR 2027\] XOR-Trellis: Ultra-Low-Complexity Dequantization and Curvature-Aware Hadamard-Free LLM Quantization](xor-trellis_ultra-low-complexity_dequantization_and_curvature-aware_hadamard-fre.md)
- [\[ICML 2025\] FlatQuant: Flatness Matters for LLM Quantization](../../ICML2025/model_compression/flatquant_flatness_matters_for_llm_quantization.md)
- [\[ICLR 2026\] SERQ: Saliency-Aware Low-Rank Error Reconstruction for LLM Quantization](../../ICLR2026/model_compression/serq_saliency-aware_low-rank_error_reconstruction_for_llm_quantization.md)
- [\[ICLR 2027\] JARQ: Joint Alternating Refinement for Quantization](jarq_joint_alternating_refinement_for_quantization.md)

</div>

<!-- RELATED:END -->

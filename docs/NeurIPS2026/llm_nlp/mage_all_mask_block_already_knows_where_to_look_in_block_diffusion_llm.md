---
title: >-
  [Paper Note] MAGE: All-[MASK] Block Already Knows Where to Look in Block Diffusion LLM
description: >-
  [NeurIPS 2026][LLM (Other)][Sparse Attention] MAGE addresses the memory bandwidth bottleneck of block diffusion LLMs by executing a single exact attention pass at Step 1 and asynchronously reusing top-k KV indices across all remaining denoising steps, achieving up to 6.82x speedup with near-lossless accuracy.
tags:
  - NeurIPS 2026
  - LLM (Other)
  - Sparse Attention
  - Block Diffusion LLM
  - KV Cache
date: 2026-10-30
content_hash: 23f4e4dd5218c121
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/mage_all_mask_block_already_knows_where_to_look_in_block_diffusion_llm/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/mage_all_mask_block_already_knows_where_to_look_in_block_diffusion_llm/) for clean math rendering, diagrams, and cross-venue search.

# MAGE: All-[MASK] Block Already Knows Where to Look in Block Diffusion LLM

**Conference**: NeurIPS 2026  
**arXiv**: [2602.14209](https://arxiv.org/abs/2602.14209)  
**Paper**: [https://arxiv.org/abs/2602.14209](https://arxiv.org/abs/2602.14209)  
**Area**: LLM (Other)  
**Keywords**: Block Diffusion LLM, Sparse Attention, Long-Context Inference, KV Cache, Asynchronous Dual-Stream  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/mage_all_mask_block_already_knows_where_to_look_in_block_diffusion_llm/](https://en.papernotes.org/NeurIPS2026/llm_nlp/mage_all_mask_block_already_knows_where_to_look_in_block_diffusion_llm/)  

## TL;DR

Addressing the severe recall degradation that existing dynamic estimators suffer under the per-block shared KV subset constraint in block diffusion LLMs, MAGE leverages training-induced All-[MASK] query anchoring to run a single exact attention pass at Step 1, asynchronously extracting Top-$k$ KV indices that are frozen across the remaining denoising steps to achieve up to $6.82\times$ end-to-end inference speedup with near-lossless accuracy.

## Background & Motivation

Block diffusion language models (Block dLLMs, such as Fast-dLLM v2, SDAR, and LLaDA 2.0) adapt pretrained autoregressive (AR) architectures into block-wise parallel diffusion models equipped with exact prefix KV caching, achieving high multi-token decoding throughput while matching causal model quality. However, as prompt and generation sequences extend into ultra-long context regimes (32K–128K+), self-attention computation becomes heavily dominated by the latency of high-bandwidth memory (HBM) access to the expanding KV cache. In autoregressive inference, sparse attention methods such as Quest select a lightweight Top-$k$ subset of KV pairs dynamically to relieve memory bandwidth pressure, while fully bidirectional diffusion models utilize approaches like SparseD to freeze attention masks after an initial dense phase. Direct transplantation of these existing estimators to block diffusion models, however, encounters a severe structural mismatch and devastating accuracy drops.

This failure stems from a fundamental constraint inherent to block diffusion: the $B$ tokens within a block are forwarded together in a single batched GEMM, requiring all $B$ token queries to share a single, identical per-block prefix KV subset rather than independently selecting per-token sparse subsets. In practice, the union of the individual oracle Top-$k$ subsets across the $B=32$ tokens within a block averages $4.5\times$ the per-token budget. Consequently, when page-summary estimators like Quest are applied under this per-block averaging constraint, their estimation accuracy drops by up to 25%; conversely, methods like SparseD that freeze attention across the first 20% of all denoising steps impose massive dense overhead and lack the capability to refresh sparse subsets as newly generated blocks advance.

Fortunately, the block-diffusion training objective reveals a powerful structural opportunity: training requires the network to reconstruct masked target tokens under arbitrary Bernoulli noise patterns, which exerts strong alignment pressure on the hidden states and query representations across noise levels. As a result, the block-average query of the All-[MASK] block at the initial denoising step (Step 1) already stably anchors the oracle block-level attention distribution for the entire trajectory. **Core idea: by exploiting the All-[MASK] anchoring property induced by block-diffusion training, MAGE introduces the first training-free sparse attention framework tailored for Block dLLMs—executing an exact attention pass only at Step 1 with index extraction asynchronously overlapped behind the FFN on a separate CUDA stream, and freezing these oracle Top-$k$ indices across the remaining $T-1$ steps to amortize exact computation to $1/T$ per step.**

## Method

### Overall Architecture

MAGE ([MASK]-Guided Sparse Attention) structures the $T$-step denoising trajectory of each block into two phases: Step 1 Oracle Estimation (Phase 1) and Steps 2–$T$ Sparse Denoising (Phase 2). In Phase 1, given an initial input of $B$ [MASK] tokens, the Main Stream executes standard FlashAttention and FFN forward operations without materializing the full attention score matrix; concurrently, newly projected query vectors are pushed non-blockingly to a dedicated Select Stream. The Select Stream computes the full query-key score matrix and averages across both query heads in the GQA group and block token positions, extracting the exact per-block Top-$k$ KV index set $\mathcal{S}^{*\ell}_{b,h}$. In Phase 2, denoising steps $s \in [2, T]$ retrieve only these $k$ cached KV entries via FlashInfer sparse kernels, completely bypassing dynamic estimation overhead across the remainder of the block.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Block: B All-[MASK] Tokens (Step 1)"] --> B["QKV Projection & Non-blocking Handoff<br/>Generate Q, K, V and fork hardware paths"]
    B --> C["Main Stream: Dense Forward Pass<br/>FlashAttention + FFN hides selection"]
    B --> D["Select Stream: All-Mask Block Anchoring<br/>Q·K^T GEMM & multi-head multi-token average"]
    D --> E["Exact Top-k Block Index Extraction<br/>Obtain globally stable prefix KV subset"]
    C & E --> F["Stream Synchronization & Index Freeze<br/>Lock per-layer block KV cache index sets"]
    F --> G["Multi-step Sparse Denoising (Steps 2 to T)<br/>Freeze top-k indices for sparse attention"]
    G --> H["High-confidence Token Unmasking<br/>Append to KV cache and advance to next block"]
```

### Key Designs

**1. All-[MASK] Block Anchoring: Eliminating Estimation Error Under Per-Block Sharing**  
Addressing the up to 25% recall drop caused by forcing $B$ tokens to share a single Top-$k$ subset, MAGE bypasses coarse upper-bound page approximations by extracting the exact oracle at Step 1. The authors formally establish a five-stage transmission chain linking the training objective to query geometric stability (Prediction Agreement $\to$ Hidden State Alignment $\to$ Per-position Query Gap $\to$ Block-average Query Gap $\to$ Top-$k$ Stability): minimizing cross-entropy over Bernoulli masks $\mathbf{m} \sim \text{Bern}(t)^B$ forces predictions and hidden states across noise levels to collapse onto ground-truth targets; by Jensen's inequality, the variation of the block-average query $\bar{q}^{(t)} = \frac{1}{B}\sum_{i=1}^B q_i^{(t)}$ is bounded strictly below the mean per-position query displacement:
$$\Big\|\mathbb{E}_{\mathbf{m}}[\bar{q}^{(\mathbf{m}^{*})}-\bar{q}^{(\mathbf{m})}]\Big\| \le \frac{1}{B}\sum_{i=1}^{B}\|\bar{\delta}_{i}\|$$
Consequently, the block-average query of the All-[MASK] block at $t=1$ serves as an accurate anchor against fixed prefix keys. Evaluating the exact average attention matrix at Step 1 yields the oracle per-block subset:
$$\mathcal{S}^{*\ell}_{b,h} = \operatorname{Top-}k\!\left(\frac{1}{GB}\sum_{g\in\text{group}(h)}\sum_{q\in b}\mathbf{A}^{(1)}_{\ell}[g, q, :]\right)$$
This eliminates estimator-side relaxation errors, maintaining an average recall above 84% at $k=512$, outperforming per-block Quest and matching or exceeding fine-grained per-token Quest ($p=2$).

**2. Asynchronous Dual-Stream Overlapping: Zero-Bubble Hiding of Selection Latency**  
To obtain exact attention scores at Step 1 without stalling the critical forward path, MAGE decouples execution across two concurrent CUDA streams. On the Main Stream, attention runs via FlashAttention (avoiding materializing the full score tensor into HBM) followed immediately by the compute-intensive MLP/FFN. Upon projecting $\mathbf{Q}_\ell^{(1)}$, the Main Stream enqueues its tensor reference into the Select Stream via non-blocking events. The Select Stream then executes the memory-bandwidth-bound $\mathbf{Q}\mathbf{K}^\top$ batch GEMM and Top-$k$ reduction in parallel. Because the FFN targets Tensor Cores while $\mathbf{Q}\mathbf{K}^\top$ is bottlenecked by HBM throughput, the two kernels run concurrently without hardware resource contention, constraining the critical-path latency overhead at Step 1 to a modest +1.9% to +6.4% over standard Exact Attention. The streams synchronize once at the end of Step 1, introducing zero intermediate synchronization barriers during subsequent steps.

**3. Full-Trajectory Sparse KV Cache Reuse: Amortizing Exact Cost and Maximizing Speedup**  
In Phase 2 (Steps $s \in [2, T]$), the model unmasks token positions that exceed the confidence threshold ($p_{\text{conf}}=0.95$). While conventional AR sparse estimators re-score pages at every decoding step, MAGE freezes the index set $\mathcal{S}^{*\ell}_{b,h}$ obtained in Phase 1 across all remaining $T-1$ steps. Attention at each layer and head reduces to a lightweight FlashInfer sparse kernel accessing only $k$ prefix KV entries:
$$\mathbf{o}_{\ell,h} = \operatorname{SparseAttn}\bigl(\mathbf{Q}_{\ell,h}, \mathbf{K}_{\ell,h}, \mathbf{V}_{\ell,h}, \mathcal{C}[\mathcal{S}^{*\ell}_{b,h}]\bigr)$$
Over the full $T$-step trajectory, the dense computation cost is amortized to exactly $1/T$ (approximately 3.1% at $T=32$), while the remaining 31 steps run at pure sparse speed (achieving $2.85\times$ to $5.39\times$ per-step speedup over Exact Attention), fully breaking the KV memory bandwidth wall in long-context inference.

## Key Experimental Results

### Main Results

Evaluations were conducted on an NVIDIA H100 GPU across three open block-diffusion LLM families: Fast-dLLM v2 7B, SDAR-8B-Chat, and LLaDA 2.0 mini. Benchmarks cover six LongBench tasks spanning single-document QA (NarrativeQA, Qasper), multi-document QA (HotpotQA), few-shot QA (TriviaQA), summarization (QMSum), and code completion (RepoBench-P). All sparse methods preserve exact attention for the first two layers and use block size $B=32$.

The table below reports LongBench task-level scores and averages at budget $k=512$:

| Model | Method | HotpotQA | NarrativeQA | Qasper | QMSum | RepoBench-P | TriviaQA | Average |
|---|---|---|---|---|---|---|---|---|
| **Fast-dLLM v2 7B** | Exact Attention | 42.38 | 23.63 | 36.66 | 24.16 | 51.84 | 75.49 | 42.36 |
| | **MAGE (Ours)** | **39.33** | **24.23** | **33.41** | **23.94** | **51.71** | **75.65** | **41.38** |
| | Quest | 34.74 | 15.31 | 31.60 | 22.85 | 46.69 | 61.86 | 35.51 |
| | SparseD | 40.93 | 22.93 | 31.65 | 22.90 | 51.96 | 70.20 | 40.09 |
| **SDAR-8B-Chat** | Exact Attention | 59.59 | 28.94 | 31.02 | 24.41 | 50.04 | 88.83 | 47.14 |
| | **MAGE (Ours)** | **57.17** | **28.74** | **31.11** | **23.97** | **48.41** | **88.21** | **46.27** |
| | Quest | 49.93 | 24.19 | 25.68 | 21.48 | 41.29 | 86.23 | 41.47 |
| | SparseD | 56.54 | 26.22 | 26.47 | 21.75 | 48.38 | 86.70 | 44.34 |
| **LLaDA 2.0 mini** | Exact Attention | 60.29 | 27.91 | 46.19 | 22.86 | 57.11 | 86.43 | 50.13 |
| | **MAGE (Ours)** | **58.48** | **28.48** | **46.41** | **22.86** | **56.18** | **86.70** | **49.85** |
| | Quest | 55.37 | 18.40 | 40.50 | 21.43 | 53.83 | 84.26 | 45.63 |
| | SparseD | 59.65 | 24.90 | 44.25 | 22.05 | 56.74 | 86.43 | 49.00 |

### Ablation Study

The authors empirically validated the five-stage feature alignment chain across block-diffusion models and their underlying autoregressive pre-training backbones, proving that query anchoring is an emergent property induced by block-diffusion training:

| Backbone vs. Trained Model | Stage 1: Pred KL $\downarrow$ | Stage 2: Hidden L2 $\downarrow$ | Stage 3: Per-pos Q L2 $\downarrow$ | Stage 4: Block-avg Q L2 $\downarrow$ | Stage 5: Top-$k$ Recall ($k=512$) $\uparrow$ | Note |
|---|---|---|---|---|---|---|
| Qwen3-8B (Backbone) | 2.40 | 0.57 | 0.38 | 0.28 | 0.808 | Baseline causal model |
| SDAR-8B-Chat (Trained) | 1.38 (-43%) | 0.53 (-8%) | 0.34 (-13%) | 0.22 (-23%) | **0.852 (+5%)** | Query drift drops substantially |
| Qwen2.5-7B (Backbone) | 5.66 | 0.94 | 0.38 | 0.27 | 0.753 | Baseline causal model |
| Fast-dLLM v2 7B (Trained) | 2.08 (-63%) | 0.78 (-17%) | 0.28 (-27%) | 0.18 (-35%) | **0.826 (+10%)** | Prediction agreement tightens |
| Ling-mini-base-2.0 (Backbone) | 2.61 | 0.70 | 0.45 | 0.30 | 0.769 | Baseline causal model |
| LLaDA 2.0 mini (Trained) | 0.99 (-62%) | 0.57 (-19%) | 0.36 (-20%) | 0.24 (-20%) | **0.851 (+11%)** | Top-$k$ recall surges after training |

### Key Findings

- **Near-Lossless Task Accuracy**: At $k=512$, MAGE tracks Exact Attention closely with average performance drops of only 0.98, 0.87, and 0.28 points on Fast-dLLM v2 7B, SDAR-8B-Chat, and LLaDA 2.0 mini, respectively, dramatically outperforming Quest (which drops by 6.85, 5.67, and 4.50 points). On retrieval-intensive tasks (NarrativeQA, HotpotQA), MAGE's exact anchoring provides decisive gains.
- **Massive End-to-End Speedup**: At 128K context (NTK-RoPE extrapolated) with $k=1024$ and 32 steps/block, MAGE achieves up to **$6.82\times$** end-to-end TPOB speedup over FlashInfer Exact Attention on SDAR-8B-Chat, $5.86\times$ on Fast-dLLM v2, and $3.67\times$ on LLaDA 2.0 mini, running up to $3.35\times$ faster than Quest and $2.28\times$ faster than SparseD.
- **Robust Needle-in-a-Haystack Retrieval**: In NIAH benchmarks across 8K–32K context lengths, MAGE matches Exact Attention almost perfectly (achieving 97% retrieval accuracy at 8K compared to 98% for Exact), whereas SparseD degrades across deep context cells (scoring 17%) and Quest completely collapses beyond 12K.

## Highlights & Insights

- **Theoretical Grounding of Trajectory Stability**: The paper moves beyond heuristic observations by proving through a five-stage chain that low query drift across denoising steps is a mathematical consequence of the block-diffusion Bernoulli masking objective.
- **Hardware-Aware Asynchronous Decoupling**: MAGE elegantly pairs memory-bound attention score calculation with compute-bound FFN execution on separate CUDA streams, achieving zero compute bubble and squeezing critical-path Step 1 overhead down to +1.9%–6.4%.
- **Establishing a Standard for Block Diffusion Serving**: Block diffusion LLMs have shown great promise for parallel text generation; MAGE provides the missing sparse attention infrastructure required to unlock competitive high-throughput inference in ultra-long context environments.

## Limitations & Future Work

- **Diminishing Returns in Short-Context Regimes**: MAGE targets KV cache memory access bottlenecks that dominate long contexts. When context lengths are short (e.g., $<8\text{K}$), execution time is dominated by FFN and linear projections, diminishing relative speedups.
- **KV Cache Memory Footprint Unchanged**: While MAGE drastically reduces KV memory traffic during attention, inactive KV entries remain allocated in GPU memory; combining MAGE with KV cache offloading or quantization remains an open direction.
- **Uniform Layer Budgets**: MAGE currently allocates a uniform budget $k$ across all Transformer layers; exploring layer-adaptive budget allocation could yield higher sparsity ratios.

## Related Work & Insights

- **vs. Quest (Autoregressive Sparse Attention)**: Quest computes page-level min/max bounds at every decoding step on the critical path, suffering an up to 25% recall loss under block sharing and compounding estimation latency; MAGE exploits diffusion stability to run a single exact dual-stream selection at Step 1, delivering higher recall and lower latency.
- **vs. SparseD (Bidirectional Diffusion Sparse Attention)**: SparseD requires exact attention for the first 20% of all denoising steps globally without block-level KV caching; MAGE requires exact attention for only $1/T \approx 3\%$ of steps per block, dynamically refreshing attention patterns as each new block is generated.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ [Pioneering insight connecting block-diffusion training objectives to query anchoring, supported by a rigorous 5-stage verification]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluated across 3 open-source model families on LongBench, NIAH, and hardware-level latency breakdowns]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear motivation, elegant hardware-algorithm co-design, and cohesive theoretical narrative]
- Value: ⭐⭐⭐⭐⭐ [A plug-and-play, training-free acceleration technique delivering up to 6.82x speedup with near-lossless accuracy for block diffusion LLMs]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] SelfElicit: Your Language Model Secretly Knows Where is the Relevant Evidence](../../ACL2025/llm_nlp/selfelicit_evidence_highlighting.md)
- [\[NeurIPS 2026\] Diffusion-State Policy Optimization for Masked Diffusion Language Models](diffusion_state_policy_optimization_for_masked_diffusion_language_models.md)
- [\[ACL 2025\] BIPro: Zero-shot Chinese Poem Generation via Block Inverse Prompting Constrained Generation Framework](../../ACL2025/llm_nlp/bipro_zero-shot_chinese_poem_generation_via_block_inverse_prompting_constrained_.md)
- [\[NeurIPS 2026\] Continuous Diffusion Scales Competitively with Discrete Diffusion for Language](continuous_diffusion_scales_competitively_with_discrete_diffusion_for_language.md)
- [\[NeurIPS 2026\] Training Optimal Large Diffusion Language Models](training_optimal_large_diffusion_language_models.md)

</div>

<!-- RELATED:END -->

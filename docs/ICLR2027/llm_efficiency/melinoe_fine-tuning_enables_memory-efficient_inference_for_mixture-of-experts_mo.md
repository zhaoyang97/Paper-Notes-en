---
title: >-
  [Paper Note] MELINOE: Fine-Tuning Enables Memory-Efficient Inference for Mixture-of-Experts Models
description: >-
  [ICLR 2027][LLM Efficiency][Expert Offloading] Fine-tuning MoE routers with a differentiable cache simulation loss and rank matching loss, paired with a lightweight prompt-conditioned activation predictor and INT4 cache residency, delivers 1.2-3x speedups over efficient offloading baselines and up to 14.7x over transfer-heavy baselines without sacrificing task quality.
tags:
  - ICLR 2027
  - LLM Efficiency
  - Expert Offloading
  - Mixture-of-Experts
  - Routing Locality
date: 2026-12-19
content_hash: 8ba894fe30f466e9
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/melinoe_fine-tuning_enables_memory-efficient_inference_for_mixture-of-experts_mo/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/melinoe_fine-tuning_enables_memory-efficient_inference_for_mixture-of-experts_mo/) for clean math rendering, diagrams, and cross-venue search.

# MELINOE: Fine-Tuning Enables Memory-Efficient Inference for Mixture-of-Experts Models

**Conference**: ICLR 2027  
**arXiv**: [2602.11192](https://arxiv.org/abs/2602.11192)  
**OpenReview**: [https://openreview.net/forum?id=j2MT0hGQPt](https://openreview.net/forum?id=j2MT0hGQPt)  
**Area**: LLM Efficiency  
**Keywords**: Mixture-of-Experts, Expert Offloading, Routing Locality, Memory-Efficient Inference, Cache Simulation Loss  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/melinoe_fine-tuning_enables_memory-efficient_inference_for_mixture-of-experts_mo/](https://en.papernotes.org/ICLR2027/llm_efficiency/melinoe_fine-tuning_enables_memory-efficient_inference_for_mixture-of-experts_mo/)  

## TL;DR
MELINOE fine-tunes MoE routers before deployment using a differentiable cache simulation loss and a rank matching loss, then pairs the reshaped model with a lightweight prompt-conditioned activation predictor and INT4 GPU-resident caching to concentrate per-sequence expert usage, achieving 1.2–3× higher throughput than efficient offloading baselines and up to 14.7× over transfer-heavy baselines while matching or improving downstream accuracy.

## Background & Motivation
Mixture-of-Experts (MoE) models replace dense Transformer feed-forward networks with sparsely gated sets of expert FFNs, activating only a small fraction of parameters per token to cut per-step compute. Sparse activation, however, does not relieve memory pressure: expert weights account for 93% of total parameters in OLMoE and 96% in Mixtral-8x7B, yet autoregressive decoding may route to any expert at any step. On memory-constrained GPUs where holding all experts in VRAM is infeasible, standard offloading systems keep most experts in CPU DRAM and maintain a small GPU-resident cache, fetching missing experts over PCIe on demand. Because pretraining load-balancing objectives spread routing mass across many experts, single-sequence locality remains weak—in OLMoE, the top 8 most frequently used experts in a sequence cover only ~31% of total activations—so even short 64-token generations trigger hundreds of per-layer weight transfers whose PCIe stalls dominate decoding latency.

Prior offloading systems largely treat pretrained routing as fixed and try to compensate around it at runtime. Mixtral-Offloading relies on aggressive 3-bit/4-bit mixed-precision quantization to fit more experts in VRAM at the expense of output quality; MoE-Infinity and FLoE employ runtime prefetching, yet still suffer frequent cache misses and evictions whenever token-level routing is diverse; Fiddler shifts offloaded expert computation onto the CPU to avoid weight movement, but its benefit depends heavily on CPU throughput and fades as per-expert token counts grow. The central tension is that pretrained MoE models already display weak, consistent per-sequence expert preferences, yet naively sharpening routing toward a few experts risks global router collapse—routing all inputs to the same subset of experts and eroding model expressiveness.

MELINOE treats routing as malleable and splits the problem across pre-deployment fine-tuning and post-deployment offloading. **Core idea: reshape MoE routing during pre-deployment fine-tuning with a differentiable soft-cache simulation loss that penalizes within-sequence expert churn and a Kendall-rank-based rank matching loss that preserves per-input expert ordering against collapse, then use a lightweight prompt-conditioned MLP predictor to preload quantized GPU-resident experts before decoding.**

## Method

### Overall Architecture
MELINOE is organized into a pre-deployment stage and a post-deployment stage to match the asymmetric compute budgets of model providers and memory-constrained devices. Before deployment, the provider fine-tunes the MoE router, gate projections, and LoRA adapters on expert up/down projections using a joint language modeling, cache simulation, and rank matching objective so each sequence concentrates on a compact set of experts while preserving global diversity across inputs; the provider then records per-layer average router probabilities on prompts to train a lightweight two-layer MLP activation predictor. After deployment, for every incoming prompt, the predictor scores layerwise expert preferences and proactively loads the top-$C$ HQQ INT4-quantized experts into GPU VRAM before decoding starts, while remaining experts sit in pinned CPU DRAM and are fetched asynchronously on demand under an LFU eviction policy.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Pretrained MoE & Fine-Tuning Data"] --> B["Differentiable Soft-Cache Simulation<br/>Penalize within-sequence expert churn"]
    B --> C["Rank Matching Regularization<br/>Preserve base relative expert ordering"]
    C --> D["Prompt-Conditioned Activation Predictor<br/>BGE embedding + 2-layer MLP for layerwise scores"]
    D --> E["Quantized Cache Residency & Async Offloading<br/>Preload Top-C experts + HQQ INT4 + LFU"]
    E --> F["Low-Transfer High-Throughput Decoding"]
```

### Key Designs

**1. Differentiable Soft-Cache Simulation: Directly Penalizing Cache Misses During Fine-Tuning**

Pretrained MoE routers are optimized for multi-GPU load balance rather than single-device VRAM locality, causing frequent PCIe evictions during offloaded decoding. To make transfer overhead directly differentiable during fine-tuning, MELINOE maintains a non-negative soft cache state $\mathbf{c}^{(\ell,t)} \in \mathbb{R}_{\ge 0}^{E}$ for each layer $\ell$ and token $t$, updated as an exponentially decayed history of binary Top-$K$ expert request vectors $\mathbf{r}^{(\ell,t)}$. Given decay factor $\gamma \in [0, 1]$ and simulated cache capacity $C$, once the initial cache-fill phase reaches capacity, the soft cache is recursively normalized to maintain $\|\mathbf{c}^{(\ell,t)}\|_1 = C$:

$$\mathbf{c}^{(\ell,t+1)} = \frac{\gamma Z^{(t)}\mathbf{c}^{(\ell,t)} + \mathbf{r}^{(\ell,t)}}{Z^{(t+1)}}, \quad Z^{(t+1)} = \gamma Z^{(t)} + \frac{K}{C}$$

The cache simulation loss then measures the average mismatch between requested experts and current soft cache occupancy:

$$\mathcal{L}_{cs} = \frac{1}{LT}\sum_{\ell=1}^{L}\sum_{t=1}^{T}\sum_{i=1}^{E}\mathbf{r}_i^{(\ell,t)}\bigl(1 - \mathbf{c}_i^{(\ell,t)}\bigr)$$

Requesting an expert with high recent occupancy incurs little penalty, whereas switching to uncached experts is penalized. Theoretically, $\gamma \to 0^+$ mirrors LRU eviction while $\gamma = 1$ corresponds to LFU eviction; unrolling the recursion shows that minimizing $\mathcal{L}_{cs}$ maximizes the weighted inner product between routing vectors across tokens in the same sequence without relying on non-differentiable hard Top-$C$ cache states. Setting $\gamma = 0.9$ balances long-horizon reuse (for LFU caching) with responsiveness to local shifts.

**2. Rank Matching Regularization: Preventing Router Collapse via Pairwise Margin Ordering**

Optimizing the cache simulation loss alone invites a trivial failure mode: global router collapse, where the router sends every sequence to the same small set of experts and starves the rest. Standard KL regularization against the base router distribution is poorly suited here because it penalizes probability magnitude shifts, fighting the very sharpening needed for per-sequence locality. Under Top-$K$ gating, what preserves expert specialization is the relative ordering of experts rather than exact probability values.

MELINOE therefore introduces a rank matching loss $\mathcal{L}_{rm}$ grounded in the Kendall rank correlation coefficient. Whenever the base router ranks expert $i$ above expert $j$ at layer $\ell$ and token $t$, the fine-tuned router is penalized if it fails to preserve that ordering by at least a margin $\rho$:

$$\mathcal{L}_{rm} = \frac{1}{LT}\sum_{\ell=1}^{L}\sum_{t=1}^{T}\sum_{i,j \in [E]}\mathbb{I}\!\left\{\mathbf{p}_{b,i}^{(\ell,t)} > \mathbf{p}_{b,j}^{(\ell,t)}\right\}\left[\rho - \left(\mathbf{p}_{f,i}^{(\ell,t)} - \mathbf{p}_{f,j}^{(\ell,t)}\right)\right]_+$$

where $[a]_+ = \max(0, a)$ and $\rho = 0.1$. As proven in Appendix C.2, this hinge surrogate upper-bounds $\rho \cdot \mathrm{Inv}(\mathbf{p}_f^{(\ell,t)}, \mathbf{p}_b^{(\ell,t)})$, so minimizing $\mathcal{L}_{rm}$ maximizes a lower bound on the average Kendall rank correlation between fine-tuned and base routing distributions. Each sequence amplifies its own natural base-model preferences while different prompts continue to activate distinct subsets of experts.

**3. Prompt-Conditioned Activation Predictor: Low-Overhead Proactive Prefetching**

On unadapted MoE models, prefetching predictors yield limited gains because noisy routing causes prefetched experts to be evicted before reuse. Once MELINOE concentrates per-sequence activations, expert usage becomes strongly structured by the input prompt. To exploit this, the authors encode each prompt into a 768-dimensional embedding using BGE-Base-EN-v1.5 (109M parameters) and record the fine-tuned MoE's per-layer average router probability matrix $Y(\mathbf{q}) \in \mathbb{R}^{L \times E}$ across generated responses as supervision targets.

A compact two-layer MLP (hidden dimension 1024) is trained to map prompt embeddings to layerwise preference scores by minimizing row-wise KL divergence between normalized target distributions and softmax predictions. Because both the encoder and MLP are small, predicting the entire prefetch set adds only ~0.05 s of overhead before decoding while trimming up to 0.8 s from end-to-end generation latency.

**4. Quantized Cache Residency & Async Offloading: Systems Co-Design for Constrained VRAM**

At inference time, the predictor selects the Top-$C$ predicted experts per layer for each prompt and preloads them into GPU VRAM before generation begins. All expert weights are stored in HQQ INT4 precision to enlarge effective cache capacity within tight VRAM limits. Offloaded experts remain in pinned CPU DRAM and are transferred via non-blocking asynchronous PCIe copies when cache misses occur, with an LFU eviction policy managing replacements. For batched decoding (batch size $> 1$), the predictor pools predicted expert preferences across sequences in the batch to initialize the shared cache.

### Loss & Training
The full fine-tuning objective combines standard autoregressive negative log-likelihood with both auxiliary terms:

$$\mathcal{L} = \mathcal{L}_{nll} + \lambda_{cs}\mathcal{L}_{cs} + \lambda_{rm}\mathcal{L}_{rm}$$

To keep fine-tuning memory-efficient, MELINOE updates only router weights and gate projections while applying LoRA ($r=32, \alpha=16$) to the expert MLP up and down projections, leaving all other parameters frozen. Training uses AdamW with peak learning rate $10^{-5}$, linear decay, and 0.03 warmup ratio; the simulated cache budget is deliberately tight at $C = E/4$ (16 for OLMoE, 4 for Phi-3.5-MoE, 2 for Mixtral-8x7B), trained for 3 epochs on Dolly15K ($\lambda_{cs}=0.5, \lambda_{rm}=0.1$) and 5 epochs on GSM8K ($\lambda_{cs}=0.05, \lambda_{rm}=0.01$). The activation predictor MLP is trained for 10 epochs with SGD (learning rate $2\times 10^{-4}$, momentum 0.9, batch size 16).

## Key Experimental Results

### Main Results
Experiments span three MoE backbones covering fine- to coarse-grained experts—OLMoE (6.9B total / 1.3B active, 8 of 64), Phi-3.5-MoE (42.0B / 6.6B, 2 of 16), and Mixtral-8x7B (46.7B / 12.9B, 2 of 8)—evaluated across H100, A100, and RTX 4090 GPUs with PyTorch VRAM caps of 3GB, 16GB, and 24GB respectively. MELINOE achieves **1.2–3×** higher throughput than the strongest competing offloading baselines (e.g., 22.16–23.32 vs. 14.19–14.62 tokens/s for OLMoE on H100 against FLoE; 15.99–17.17 vs. 7.61–9.44 tokens/s for OLMoE on RTX 4090 against Fiddler; 14.34–15.67 vs. 5.11–5.81 tokens/s for Phi-3.5-MoE on A100) and up to **14.7×** speedup over transfer-heavy DeepSpeed-MoE on Mixtral-8x7B with RTX 4090, while consistently outperforming all baselines in downstream task quality:

| Method | Dolly15K ROUGE-L (OLMoE) | Dolly15K ROUGE-L (Phi-3.5) | Dolly15K ROUGE-L (Mixtral) | GSM8K Acc % (OLMoE) | GSM8K Acc % (Phi-3.5) | GSM8K Acc % (Mixtral) |
|--------|--------------------------|----------------------------|----------------------------|---------------------|-----------------------|-----------------------|
| Base Model / Fiddler / DeepSpeed-MoE / MoE-Infinity | 0.1851 | 0.2067 | 0.2159 | 79.21 | 55.45 | 77.23 |
| Mixtral-Offloading | 0.1734 | 0.2025 | 0.2086 | 72.28 | 51.49 | 61.39 |
| FLoE | 0.1775 | 0.1884 | 0.2212 | 63.34 | 53.47 | 60.40 |
| **MELINOE (Ours)** | **0.2486** | **0.2270** | **0.2361** | **80.20** | **63.37** | **79.21** |

### Ablation Study
The table below isolates the effects of routing fine-tuning and proactive prefetching over 64-token generations, reporting throughput in tokens/s and average transfers per layer in parentheses (Tx/L):

| Config | Dolly15K OLMoE ($C=16$) | Dolly15K Mixtral-8x7B ($C=5$) | GSM8K OLMoE ($C=16$) | GSM8K Mixtral-8x7B ($C=5$) |
|--------|-------------------------|-------------------------------|----------------------|----------------------------|
| Base Model | 15.15 (727) | 3.37 (105) | 15.10 (771) | 3.59 (100) |
| Fine-Tuned Model | 23.35 (240) | 8.36 (48) | 24.88 (255) | 7.82 (52) |
| **Fine-Tuned + Prefetch** | **24.10 (229)** | **8.98 (46)** | **25.00 (250)** | **8.60 (48)** |

Because MELINOE's fine-tuning is orthogonal to runtime offloading engines, dropping its fine-tuned checkpoint directly into existing baselines yields substantial throughput gains (tokens/s):

| Baseline | Dolly15K OLMoE | Dolly15K Phi-3.5-MoE | GSM8K OLMoE | GSM8K Phi-3.5-MoE |
|----------|----------------|----------------------|-------------|-------------------|
| FLoE | 14.19 | 5.23 | 14.62 | 5.61 |
| FLoE + MELINOE Fine-Tuning | **20.11** (+5.92) | **6.28** (+1.05) | **20.24** (+5.62) | **9.56** (+3.95) |
| Mixtral-Offloading | 5.70 | 8.58 | 5.55 | 8.52 |
| Mixtral-Offloading + MELINOE Fine-Tuning | **9.22** (+3.52) | **8.96** (+0.38) | **9.07** (+3.52) | **8.91** (+0.39) |

### Key Findings
- **Fine-tuning drives most of the speedup, with prefetching adding cheap gains**: Fine-tuning alone cuts per-layer transfers by ~3× on OLMoE (727→240, 771→255) and by roughly half on coarse-grained Mixtral-8x7B (where a single unquantized expert transfer costs 5–6 ms even on PCIe 5 x16), yielding 2.2–2.5× throughput gains; prefetching adds ~0.05 s upfront yet saves up to 0.8 s end to end.
- **Routing locality outweighs sheer cache expansion via quantization**: Under matched VRAM on OLMoE (Appendix D.5), quantizing the base model to HQQ INT4 triples resident experts from 8 to 24 per layer but only raises throughput from 13.98 to 15.80 tokens/s on Dolly15K, whereas the unquantized fine-tuned model with just 8 resident experts reaches 22.77 tokens/s, and combining both reaches 25.99 (Dolly15K) and 28.59 tokens/s (GSM8K).
- **Throughput gains transfer out-of-distribution and hold over long horizons**: Fine-tuning solely on GSM8K still achieves 10.44 tokens/s on Dolly15K for Phi-3.5-MoE (beating Mixtral-Offloading at 8.58) and 8.21 tokens/s for Mixtral-8x7B (only 1.14 below in-distribution fine-tuning). Across output lengths from 64 to 1024 tokens, both perplexity and throughput remain stable without long-horizon degradation.
- **Cache decay and eviction policy must align**: Small $\gamma$ (0.1) favors LRU over LFU (314 vs. 329 Tx/L), while $\gamma=0.9$ paired with LFU achieves the lowest transfer count (253 Tx/L). Pushing $\lambda_{cs}$ too high sharply increases perplexity, making moderate auxiliary weights essential.

## Highlights & Insights
- **Reframing systems offloading as differentiable routing optimization**: Rather than treating pretrained routing as immutable and compensating solely at inference time, MELINOE turns cache misses into a smooth training objective. Because the resulting checkpoint is runtime-agnostic, it composes cleanly with existing systems like FLoE and Mixtral-Offloading.
- **Rank matching instead of KL regularization for Top-$K$ gates**: Penalizing pairwise rank inversions via a Kendall-inspired hinge loss avoids the tension between KL probability matching and routing concentration, allowing sharp per-sequence locality while maintaining global expert diversity.
- **Transferable paradigm**: Pairing a differentiable cache-miss proxy with an order-preserving regularizer can transfer to other memory-hierarchy bottlenecks—such as KV-cache eviction in long-context attention or dynamic multimodal routing—whenever post-training can shape access locality ahead of deployment.

## Limitations & Future Work
- **Limited fine-tuning scale and OOD quality reporting**: Experiments fine-tune only on Dolly15K and GSM8K; although out-of-distribution throughput remains strong, cross-distribution task accuracy is not reported, leaving open how well routing locality generalizes after large-scale general-purpose post-training.
- **Confounded in-domain quality gains**: Because MELINOE is fine-tuned with $\mathcal{L}_{nll}$ on the target datasets while baselines evaluate the unadapted base model, Table 2 lacks a pure-SFT ($\lambda_{cs}=\lambda_{rm}=0$) control to isolate whether the auxiliary locality losses introduce any minor quality trade-off.
- **Uniform and static per-layer cache budgets**: Every MoE layer currently receives the same fixed number of cached experts $C$ throughout decoding; allocating layer-specific budgets by routing entropy and dynamically resizing the cache as the KV cache grows during very long generations are natural next steps.

## Related Work & Insights
- **vs Mixtral-Offloading / FLoE**: Both keep pretrained routing fixed and rely on aggressive quantization, activation sparsity, or runtime prefetching, which can hurt quality or falter under diverse routing; MELINOE directly increases routing locality via fine-tuning and can even accelerate both systems when used as a drop-in checkpoint.
- **vs Fiddler / MoE-Infinity**: Fiddler executes uncached experts on CPU and MoE-Infinity prefetches via K-means history profiling without changing weights; MELINOE pays a modest pre-deployment fine-tuning cost to achieve more consistent PCIe transfer reductions across hardware setups.
- **vs Oracle-MoE / BlockFFN**: Both enforce routing locality during pretraining, which is expensive and cannot retrofit existing open-source MoE checkpoints; MELINOE operates as a lightweight LoRA + router fine-tuning recipe applicable to 40B+ off-the-shelf MoE models.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Turning hardware cache misses into a differentiable soft-cache loss paired with rank matching is a clean, well-motivated shift in perspective.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong coverage across three MoE granularities, three GPUs, ablations, and baseline composition, though a pure-SFT quality baseline and broader general-purpose benchmarks are missing.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, disciplined mathematical justification in the appendix, and transparent implementation details.
- Value: ⭐⭐⭐⭐☆ Practical, lightweight, and orthogonal to existing offloading stacks, making it immediately useful for deploying large MoE models under tight VRAM budgets.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] ReMoE: Boosting Expert Reuse through Router Fine-Tuning in Memory-Constrained MoE LLM Inference](../../ICML2026/llm_efficiency/remoe_boosting_expert_reuse_through_router_fine-tuning_in_memory-constrained_moe.md)
- [\[ICLR 2027\] LazyFlash: Forward-Dense, Backward-Sparse Attention for Accelerated Long-Context Fine-Tuning](lazyflash_forward-dense_backward-sparse_attention_for_accelerated_long-context_f.md)
- [\[ICML 2025\] Mixture of Lookup Experts](../../ICML2025/llm_efficiency/mixture_of_lookup_experts.md)
- [\[ICLR 2027\] MSA: Memory Sparse Attention for Efficient End-to-End Memory Model Scaling to 100M Tokens](msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100.md)
- [\[ACL 2026\] Alloc-MoE: Budget-Aware Expert Activation Allocation for Efficient Mixture-of-Experts Inference](../../ACL2026/llm_efficiency/alloc-moe_budget-aware_expert_activation_allocation_for_efficient_mixture-of-exp.md)

</div>

<!-- RELATED:END -->

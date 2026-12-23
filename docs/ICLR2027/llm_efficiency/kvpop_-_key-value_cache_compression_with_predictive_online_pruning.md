---
title: >-
  [Paper Note] KVpop - Key-Value Cache Compression with Predictive Online Pruning
description: >-
  [ICLR 2027][LLM Efficiency][KV Cache Compression] KVpop supervises lightweight delayed mLSTM scorers with training-only transposed-attention future targets to achieve bounded KV cache pruning, retaining 97%-100% dense math reasoning performance at 88% compression.
tags:
  - ICLR 2027
  - LLM Efficiency
  - KV Cache Compression
  - Sparse Attention
  - Predictive Eviction
date: 2026-12-19
content_hash: add8fc176fe95cfe
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/kvpop_-_key-value_cache_compression_with_predictive_online_pruning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/kvpop_-_key-value_cache_compression_with_predictive_online_pruning/) for clean math rendering, diagrams, and cross-venue search.

# KVpop - Key-Value Cache Compression with Predictive Online Pruning

**Conference**: ICLR 2027  
**arXiv**: [2607.05061](https://arxiv.org/abs/2607.05061)  
**OpenReview**: [https://openreview.net/forum?id=QbNnbiHvpL](https://openreview.net/forum?id=QbNnbiHvpL)  
**Area**: LLM Efficiency  
**Keywords**: KV cache compression, sparse attention, online eviction policy, future-attention supervision, mLSTM  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/kvpop_-_key-value_cache_compression_with_predictive_online_pruning/](https://en.papernotes.org/ICLR2027/llm_efficiency/kvpop_-_key-value_cache_compression_with_predictive_online_pruning/)  

## TL;DR
KVpop is a sparse-attention retrofit that trains lightweight per-head importance scorers at the eviction boundary using future-attention targets computed via a training-only transposed-attention pass, and supports delayed mLSTM scoring to leverage near-future window context, preserving 97% and 100% of dense mathematical reasoning accuracy on Qwen3-4B and Qwen3-8B at 88% KV cache compression.

## Background & Motivation
Autoregressive large language models rely on a key-value (KV) cache to avoid recomputing past states during decoding, yet linear cache growth with sequence length creates a severe memory bottleneck in long-context and extended reasoning workloads. Prior approaches fall into three broad families. Sparse retrieval methods such as Quest, Native Sparse Attention, and DeepSeek Sparse Attention reduce per-step attention compute by selecting blocks or tokens dynamically, but they still store the full KV history and therefore cannot enforce a strict memory bound. Training-free heuristic eviction policies such as StreamingLLM, H2O, TOVA, SnapKV, and Expected Attention bound memory using structural priors or online attention proxies, yet tokens that appear locally unimportant often become critical dozens or thousands of steps later in reasoning traces. Learned eviction retrofits such as Dynamic Memory Compression (DMC) and Dynamic Memory Sparsification (DMS) adapt the backbone to sparse caches during post-training, mitigating the train-inference mismatch.

Two fundamental limitations remain in existing learned eviction policies. First, none directly supervise which tokens will actually matter to future queries; DMS optimizes binary eviction gates via Gumbel-sigmoid relaxations without an explicit future-utility target, which encourages heterogeneous "winner-takes-all" capacity concentration in a few heads. Second, even when a method keeps a protected recent sliding window to defer physical deletion, the keep-or-drop decision is still committed at token insertion time, discarding all near-future evidence that arrives while the token sits inside the protected window.

Because a token only enters long-range competition when it exits the protected window, scoring can wait until that eviction boundary and be explicitly supervised by the attention mass the token attracts afterward. **Core idea: formulate fixed-budget KV cache eviction as boundary-level supervised ranking against future-attention mass computed without dense map materialization via transposed attention, paired with a delayed stateful mLSTM scorer that incorporates near-future window context before deciding retention.**

## Method

### Overall Architecture
KVpop retrofits a pretrained dense Transformer without altering its backbone architecture by attaching a lightweight importance scorer to each KV head. At decoding time, every KV head enforces a strict fixed budget $B = s + w + k$, comprising $s$ initial attention sinks, a protected sliding window of the $w$ most recent tokens, and the top-$k$ older tokens ranked by predicted effective scores. During training, the forward pass constructs a running prefix top-$k$ sparse mask on the fly inside FlexAttention and outputs per-query sparse log-sum-exp (LSE) normalizers; a training-only transposed-attention pass then reuses those normalizers to compute future-attention targets for all keys, supervising the scorer exclusively through a pairwise loss at the eviction boundary while the backbone is updated only by KL distillation. At inference, the transposed pass and supervision branch are removed entirely, leaving constant-memory bounded decoding.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["Cached Keys & Values [k; v]"] --> S1["Delayed Stateful Scorer<br/>mLSTM updates through q, reads out for q-w"]
    S1 --> S2["Running Prefix Top-k Sparse Attention<br/>Decayed static priority + Fenwick cutoff + FlexAttention"]
    S2 -->|Inference path| OUT["Bounded Budget B Compact KV Cache Output"]
    S2 -->|Training: reuse sparse LSE| S3["Transposed-Attention Future Target<br/>Swap Q/K to compute post-window attention mass"]
    S3 --> S4["Eviction-Boundary Ranking Loss<br/>Pairwise logistic loss; detached from backbone"]
```

### Key Designs

**1. Delayed Stateful Scorer: Use near-future protected-window context before committing at the eviction boundary**

Stateless scorers and DMS-style gates must judge a token's long-range value the instant it enters the cache, before seeing how the subsequent reasoning unfolds. KVpop feeds each per-KV-head scorer solely from already cached quantities $[k_{h,t}; v_{h,t}]$, which naturally aligns with grouped-query attention (GQA) heads and avoids storing extra hidden states. Alongside a lightweight two-layer SiLU MLP stateless baseline (`KVpop_mlp`), KVpop equips each KV head with a streamlined mLSTM scorer (without an output gate, using Hedgehog softmax feature maps). At query position $q$, the mLSTM first updates its matrix memory and normalizer with all tokens up through $q$, and then queries that updated memory using the projected feature vector of the newly eligible token $t_{\mathrm{new}} = q - w$ that has just exited the protected window:

$$\bm{h}_{h,t_{\mathrm{new}}} = \frac{\tilde{\bm{q}}_{h,t_{\mathrm{new}}}^{\top}\bm{C}_{h,q}}{\tilde{\bm{q}}_{h,t_{\mathrm{new}}}^{\top}\bm{z}_{h,q}}, \qquad \hat{r}_{h,t_{\mathrm{new}}} = \bm{a}_{h}^{\top}\operatorname{SiLU}(\bm{h}_{h,t_{\mathrm{new}}}) + b_{h}$$

This time-shifted readout is strictly causal at step $q$ because the memory only contains tokens up to $q$, yet it is forward-looking relative to $t_{\mathrm{new}}$, incorporating $w$ steps of near-future context. Unlike DMS, which only defers physical deletion while freezing the decision at insertion, KVpop delays the scoring decision itself until the token actually faces eviction.

**2. Running Prefix Top-k Sparse Attention: Factorize temporal decay into static priorities for mask-free parallel training**

Enforcing a bounded cache is straightforward during step-by-step decoding, but parallel training over sequence length $S$ requires applying query-dependent top-$k$ masks without sorting from scratch at every position or materializing an $S \times S$ boolean mask. KVpop adds a learned per-KV-head decay factor $\gamma_h \in (0, 1)$ to form effective scores $r_{h,t}(q) = r_{h,t} + \lfloor (q - t)/n \rfloor \log \gamma_h$, introducing a recency bias so high-scoring old tokens do not lock cache slots indefinitely. When the decay step size is $n = 1$, the query-dependent offset $q \log \gamma_h$ is shared across all eligible tokens, so top-$k$ selection at every query reduces exactly to ranking by static priority $\bar{r}_{h,t} = r_{h,t} - t \log \gamma_h$.

With static priorities, KVpop sorts all tokens once per head to obtain global ranks and scans $q$ from left to right. Advancing $q$ by one adds exactly one newly eligible token $t = q - w$ into a Triton-implemented Fenwick tree, and binary lifting retrieves the $k$-th best rank cutoff $\tau_q$ in $O(S \log S)$ time and $O(S)$ memory per head. This rank-threshold predicate is passed directly into FlexAttention, generating the sparse mask on the fly inside the fused kernel without allocating a dense attention mask.

**3. Transposed-Attention Future Target: Compute post-window attention mass in one training-only kernel call**

To supervise long-term token utility directly, KVpop defines the target as the mean attention probability mass a key receives from all future queries $d \ge t + w$ after leaving the protected window. Because $G$ query heads share one KV head under GQA, the per-group log-masses are aggregated via max pooling so that any token crucial to even a single query head is preserved:

$$m^{(h,g)}_{t} = \frac{1}{\max(1, S - (t+w))}\sum_{d=t+w}^{S-1} p^{(h,g)}_{d \to t}, \qquad r^{\mathrm{tgt}}_{h,t} = \max_{g} \log\big(\epsilon + m^{(h,g)}_{t}\big)$$

Evaluating this column-wise sum naively would require materializing the $S \times S$ dense attention probability matrix. Instead, KVpop expresses $\log \sum_{d=t+w}^{S-1} \exp(\ell^{(h,g)}(d,t) - \mathrm{LSE}^{(h,g)}_d)$ as a second FlexAttention pass with queries and keys swapped: original keys act as queries, original queries act as keys, a score modifier subtracts the original per-query log-normalizer, and a block mask enforces $d \ge t + w$. The kernel's auxiliary LSE output immediately yields the future-attention log-mass for all keys in parallel. Moreover, KVpop reuses the sparse normalizers $\widetilde{\mathrm{LSE}}$ already returned by the student's sparse forward pass rather than running an extra dense causal pass, matching dense-LSE downstream quality while adding zero inference overhead.

**4. Eviction-Boundary Ranking Loss: Focus supervision on the keep-or-drop cutoff and decouple gradients**

Under a fixed budget, cache membership changes only according to whether the newly eligible token $t_{\mathrm{new}}$ outranks the last retained token $t_{\mathrm{bnd}}$ under the teacher's decayed ranking. Applying the same per-head decay $\gamma_h$ to the future-attention targets yields teacher binary retention labels $y_{q,h} \in \{+1, -1\}$ and boundary tokens $t_{\mathrm{bnd}}$. On sampled saturated query positions ($q \ge s + w + k$), KVpop optimizes a weighted pairwise logistic loss directly at this boundary:

$$\mathcal{L}_{\mathrm{score}} = \mathbb{E}_{q,h}\left[\omega_{q,h}\operatorname{softplus}\left(-y_{q,h}\frac{\hat{r}_{h,t_{\mathrm{new}}}(q)-\hat{r}_{h,t_{\mathrm{bnd}}}(q)}{\tau}\right)\right]$$

The weight $\omega_{q,h}$ multiplies a margin weight (downweighting ambiguous near-ties in teacher scores) by a headwise keep/drop balancing factor, costing $O(1)$ per sampled query once teacher cutoffs are known. Crucially, scorer inputs are detached from the backbone computation graph: $\mathcal{L}_{\mathrm{score}}$ updates only scorer parameters, whereas the base Transformer weights are trained solely via KL distillation, preventing auxiliary ranking gradients from degrading language modeling.

### Loss & Training
KVpop is trained on Qwen3-4B-Instruct-2507 and Qwen3-8B (with thinking mode enabled) across 8 H100 GPUs using PyTorch FSDP for 2,000 steps (2B tokens total) at sequence length $S = 16384$ and global batch size 128. Training sequences are drawn from the high-reasoning-effort subset of Nemotron-Math v2 (filtered to $\le 16384$ tokens) with sequence packing and without resetting attention masks across packed boundaries. Backbone parameters are distilled against the full-attention teacher using forward KL divergence truncated to the teacher's top-256 logits (temperature 1) at a constant learning rate of $8 \times 10^{-5}$; scorer parameters use AdamW (weight decay $10^{-4}$) with 100 warmup steps and a cosine schedule from $10^{-3}$ down to $8 \times 10^{-5}$. Default cache settings use $s = 4$ sinks, $w = 256$ protected window tokens, decay bounds $[0.999, 0.999999]$, and boundary loss temperature $\tau = 1.0$. To ensure equal memory footprint across variants, the stateful KVpop reduces its top-$k$ slot count to offset the mLSTM recurrent state overhead.

## Key Experimental Results

### Main Results
The primary evaluation measures Pass@1 (estimated from 16 rollouts per prompt) on AIME 2024/2025 and HMMT (Feb/Nov 2025) under two per-head budgets $B \in \{4096, 2048\}$, corresponding to 75% and 88% compression ratios (CR) relative to the 16k training context. Baselines include the full-attention teacher, training-free eviction (StreamingLLM, TOVA), fixed-pattern retrofitting (StreamingLLM+), and parameter-matched learned eviction (DMS).

| Model & Compression | Method | AIME 24 | AIME 25 | HMMT 2502 | HMMT 2511 | Avg (Abs) | Relative (Rel) |
|---|---|---|---|---|---|---|---|
| Qwen3-4B (Dense) | Teacher | 0.61 | 0.46 | 0.30 | 0.43 | 0.45 | 1.00 |
| Qwen3-4B (CR=75%) | StreamingLLM | 0.47 | 0.33 | 0.24 | 0.33 | 0.34 | 0.76 |
| Qwen3-4B (CR=75%) | TOVA | 0.56 | 0.38 | 0.28 | 0.10 | 0.33 | 0.73 |
| Qwen3-4B (CR=75%) | StreamingLLM+ | 0.55 | 0.44 | 0.30 | 0.36 | 0.41 | 0.92 |
| Qwen3-4B (CR=75%) | DMS | 0.62 | 0.44 | 0.28 | 0.38 | 0.43 | 0.96 |
| Qwen3-4B (CR=75%) | KVpop_mlp | 0.62 | 0.43 | 0.29 | 0.40 | 0.44 | 0.98 |
| Qwen3-4B (CR=75%) | **KVpop** | 0.62 | 0.44 | 0.31 | 0.39 | **0.44** | **0.98** |
| Qwen3-4B (CR=88%) | StreamingLLM | 0.30 | 0.23 | 0.15 | 0.17 | 0.21 | 0.47 |
| Qwen3-4B (CR=88%) | TOVA | 0.36 | 0.23 | 0.19 | 0.28 | 0.26 | 0.58 |
| Qwen3-4B (CR=88%) | StreamingLLM+ | 0.45 | 0.33 | 0.26 | 0.29 | 0.33 | 0.74 |
| Qwen3-4B (CR=88%) | DMS | 0.58 | 0.41 | 0.27 | 0.35 | 0.40 | 0.89 |
| Qwen3-4B (CR=88%) | KVpop_mlp | 0.59 | 0.44 | 0.27 | 0.38 | 0.42 | 0.93 |
| Qwen3-4B (CR=88%) | **KVpop** | 0.61 | 0.44 | 0.30 | 0.39 | **0.44** | **0.97** |
| Qwen3-8B (Dense) | Teacher | 0.58 | 0.49 | 0.28 | 0.37 | 0.43 | 1.00 |
| Qwen3-8B (CR=75%) | StreamingLLM | 0.13 | 0.11 | 0.03 | 0.05 | 0.08 | 0.19 |
| Qwen3-8B (CR=75%) | TOVA | 0.37 | 0.23 | 0.15 | 0.28 | 0.26 | 0.60 |
| Qwen3-8B (CR=75%) | StreamingLLM+ | 0.53 | 0.41 | 0.25 | 0.35 | 0.39 | 0.91 |
| Qwen3-8B (CR=75%) | DMS | 0.56 | 0.45 | 0.27 | 0.35 | 0.41 | 0.95 |
| Qwen3-8B (CR=75%) | KVpop_mlp | 0.59 | 0.46 | 0.30 | 0.38 | 0.43 | 1.00 |
| Qwen3-8B (CR=75%) | **KVpop** | 0.57 | 0.48 | 0.31 | 0.38 | **0.44** | **1.00** |
| Qwen3-8B (CR=88%) | StreamingLLM | 0.13 | 0.11 | 0.03 | 0.05 | 0.08 | 0.19 |
| Qwen3-8B (CR=88%) | TOVA | 0.08 | 0.07 | 0.09 | 0.08 | 0.08 | 0.19 |
| Qwen3-8B (CR=88%) | StreamingLLM+ | 0.42 | 0.30 | 0.18 | 0.24 | 0.29 | 0.67 |
| Qwen3-8B (CR=88%) | DMS | 0.52 | 0.38 | 0.22 | 0.31 | 0.36 | 0.84 |
| Qwen3-8B (CR=88%) | KVpop_mlp | 0.57 | 0.39 | 0.31 | 0.40 | 0.42 | 0.98 |
| Qwen3-8B (CR=88%) | **KVpop** | 0.58 | 0.44 | 0.31 | 0.39 | **0.43** | **1.00** |

To assess out-of-domain transfer beyond mathematical reasoning, the authors evaluate the math-distilled Qwen3-4B models on GPQA Diamond (STEM accuracy) and LiveCodeBench v6 (code generation Pass@1).

| Compression | Method | GPQA-D | LiveCodeBench v6 (LCB) |
|---|---|---|---|
| Dense | Teacher | 0.59 | 0.35 |
| CR=75% | StreamingLLM / TOVA / StreamingLLM+ | 0.54 / 0.58 / 0.55 | 0.36 / 0.34 / 0.32 |
| CR=75% | DMS | 0.55 | 0.37 |
| CR=75% | **KVpop_mlp** / KVpop | **0.59** / 0.57 | **0.35** / 0.33 |
| CR=88% | StreamingLLM / TOVA / StreamingLLM+ | 0.49 / 0.54 / 0.52 | 0.35 / 0.35 / 0.29 |
| CR=88% | DMS | 0.54 | 0.35 |
| CR=88% | **KVpop_mlp** / KVpop | **0.57** / 0.56 | **0.35** / 0.34 |

### Ablation Study
Controlled comparisons isolate the contributions of sparse retrofitting, future-attention supervision, delayed mLSTM scoring, oracle recall, and long-generation systems efficiency (batch size 1 up to 131k tokens on Qwen3-8B).

| Config / Comparison | Key Metric | Note |
|---|---|---|
| StreamingLLM → StreamingLLM+ (4B/8B, CR=88%) | Rel. score 0.47→0.74 / 0.19→0.67 | Adapting the backbone to a fixed sparse pattern recovers part of the drop, but a large gap remains |
| DMS → KVpop_mlp (4B/8B, CR=88%) | Rel. score 0.89→0.93 / 0.84→0.98 | At matched scorer parameters, replacing Gumbel-sigmoid gates with future-attention boundary supervision adds 4–14 relative points |
| KVpop_mlp → KVpop (4B/8B, CR=88%) | Rel. score 0.93→0.97 / 0.98→1.00 | Delayed mLSTM scoring closes the remaining gap under aggressive compression despite using fewer top-$k$ slots to equalize memory |
| Immediate mLSTM → Delayed mLSTM (2,000 steps) | Token accuracy +0.2 pts | Without delayed readout, mLSTM commits at insertion and loses access to protected-window context |
| Oracle alignment (4B, CR=75%) | 81% global mean top-$k$ recall | Learned KVpop scorer closely reproduces the full-attention teacher's future top-$k$ retention set |
| Peak VRAM at 16k→131k decoding (8B, CR=75%) | Dense 18GB→36GB vs KVpop ~19GB | Dense VRAM doubles while KVpop grows by only 19% and achieves lower latency than both Dense and DMS at 131k |

### Key Findings
- **Future-attention supervision drives the largest gain**: Even the stateless two-layer MLP variant (`KVpop_mlp`) outperforms parameter-matched DMS by 14 relative points on Qwen3-8B at 88% compression (0.98 vs 0.84), showing that explicit future-utility supervision matters more than gate parameterization alone.
- **Delayed scoring shines on long reasoning under tight budgets, whereas stateless scoring edges ahead on shorter out-of-domain tasks**: Delayed mLSTM (`KVpop`) gains another 2–4 relative points over `KVpop_mlp` on AIME/HMMT at 88% compression, while `KVpop_mlp` slightly leads on GPQA-D and LiveCodeBench (0.59/0.35 vs 0.57/0.33 at 75% CR) because the stateful model trades away a few long-range top-$k$ slots to pay for its recurrent state memory.
- **Content-aware structural retention**: Visualizing retention across the final 112 evictable tokens of math traces reveals that KVpop frequently evicts purely numeric intermediate values while preserving structural reasoning tokens such as discourse markers (`Thus`), operational verbs (`multiplies`), and mathematical symbols (`=`); layer 1 is an exception that retains nearly all tokens across heads, consistent with broad early-layer processing.
- **Homogeneous budgets vs. winner-takes-all**: Appendix analysis of DMS shows its dynamic gates collapse many early and late heads to sliding-window attention while concentrating long-range capacity into a small subset of heads. KVpop enforces a uniform per-head budget by construction, facilitating regular GPU execution and stable decoding throughput.
- **Note on reported headline numbers**: The introduction and conclusion state 95%/94% retention on Qwen3-4B and 95%/99% on Qwen3-8B at 75%/88% compression, whereas Table 1 and Section 4.1 report higher average relative scores (98%/97% on 4B and 100%/100% on 8B); this minor discrepancy appears to be an unaligned text update across drafts, and Table 1 provides the per-benchmark breakdown.

## Highlights & Insights
- **Transposed-attention LSE trick for future-attention targets**: Swapping queries and keys in a second FlexAttention call while subtracting cached sparse LSE normalizers turns a column-wise probability sum into a hardware-efficient auxiliary LSE reduction, eliminating $O(S^2)$ dense attention materialization; this technique transfers directly to any sparse-attention or token-pruning method needing future-utility labels.
- **Turning delayed deletion into delayed decision**: Rather than treating the protected sliding window solely as a safety buffer before eviction, KVpop exploits it as a strictly causal lookahead window for a cached-`[k; v]` mLSTM scorer, feeding near-future context into the retention decision without storing extra backbone activations.
- **Static priority factorization with a Triton Fenwick tree**: Setting the decay step to $n=1$ reduces query-dependent decayed top-$k$ ranking to a single global sort plus $O(S \log S)$ running rank cutoffs, cleanly bridging parallel FlexAttention training with exact fixed-budget autoregressive decoding.

## Limitations & Future Work
- **Homogeneous per-head budget constraint**: Enforcing an identical budget $B$ across all layers and KV heads simplifies GPU execution, but the authors note that hybrid dense-sparse layers or layer-adaptive allocations could improve the quality-efficiency frontier further.
- **Post-training retrofit scope and narrow stateful exploration**: KVpop is evaluated only as a post-training retrofit on dense pretrained models rather than pretraining from scratch, and mLSTM is the sole stateful architecture tested without comparisons against Mamba or Gated DeltaNet scorers.
- **Benchmark and ablation coverage**: Experiments focus on Qwen3-4B/8B math reasoning and two shorter out-of-domain benchmarks, omitting ultra-long-context retrieval suites (e.g., RULER or Needle-in-a-Haystack), larger backbones (32B+), and quantitative ablations over window size $w$, decay bounds $\gamma_h$, or max-vs-mean GQA aggregation.
- **Future directions**: Offline precomputation of top-256 teacher logits to eliminate loading the teacher during training, hybrid dense-sparse layer schedules (especially preserving broader capacity in early layers), and evaluation on multi-turn and long-document retrieval workloads.

## Related Work & Insights
- **vs DMS (Dynamic Memory Sparsification)**: DMS trains dynamic eviction gates with Gumbel-sigmoid relaxations and defers removal via a sliding window, but commits decisions at insertion without future-attention supervision and concentrates capacity in few heads; KVpop supervises boundary rankings with future attention and delays scoring itself, gaining 8–16 relative points at 88% compression with lower long-context latency.
- **vs TOVA / H2O / SnapKV / Expected Attention**: Training-free eviction relies on historical attention accumulation or analytical query priors with zero retrofitting cost, but suffers severe degradation under aggressive compression on long reasoning traces; KVpop's 2B-token retrofit and explicit future-attention targets avoid train-inference mismatch and retain near-dense accuracy.
- **vs Native Sparse Attention / DeepSeek Sparse Attention / Quest**: Sparse retrieval methods reduce attention compute without irreversible deletion, yet they retain the full KV cache in memory; KVpop enforces a strict constant per-head memory ceiling, holding peak VRAM near 19GB at 131k tokens compared to 36GB for dense attention.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly unifies transposed-attention future targets, boundary-aware pairwise ranking, and delayed mLSTM scoring with strong systems execution.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers two model scales, two high compression ratios, out-of-domain transfer, and 131k-token VRAM/latency benchmarks, though long-document retrieval and hyperparameter ablations are missing.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, thorough mathematical derivations, and helpful pseudocode, with a minor numerical mismatch between summary prose and Table 1.
- Value: ⭐⭐⭐⭐⭐ Delivers near-lossless long-chain reasoning at 88% KV compression via a modest 2B-token retrofit, offering immediate practical value for reasoning-model deployment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] BasisKV: Value Latents for Communication and Key Routing](basiskv_value_latents_for_communication_and_key_routing.md)
- [\[ICLR 2027\] RACE: RoPE-Aligned Attention Compression Based On Query-Key Activation Energies](race_rope-aligned_attention_compression_based_on_query-key_activation_energies.md)
- [\[ICLR 2027\] EchoPress: Query-Agnostic KV Cache Pruning via Virtual Context Reconstruction](echopress_query-agnostic_kv_cache_pruning_via_virtual_context_reconstruction.md)
- [\[ICLR 2027\] SAC: Disaggregated KV Cache System for Sparse Attention LLMs with CXL](sac_disaggregated_kv_cache_system_for_sparse_attention_llms_with_cxl.md)
- [\[ICLR 2027\] D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding](d-cut_adaptive_verification_depth_pruning_for_batched_speculative_decoding.md)

</div>

<!-- RELATED:END -->

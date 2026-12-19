---
title: >-
  ICLR2027 LLM Efficiency Papers · 28 Notes
description: >-
  28 ICLR2027 papers in the LLM Efficiency area, covering Model Compression, Diffusion Models, LLM, Compression and more. Each note has TL;DR, motivation, method, experiments, highlights, and limitations — 5-minute reads of core ideas.
tags:
  - "ICLR2027"
  - "LLM Efficiency"
  - "AI paper notes"
  - "paper summaries"
  - "Model Compression"
  - "Diffusion Models"
  - "LLM"
  - "Compression"
item_list:
  - u: "basiskv_value_latents_for_communication_and_key_routing/"
    t: "BasisKV: Value Latents for Communication and Key Routing"
  - u: "canzona_a_unified_asynchronous_and_load-balanced_framework_for_distributed_matri/"
    t: "Canzona: A Unified, Asynchronous, and Load-Balanced Framework for Distributed Matrix-based Optimizers"
  - u: "cisa_retrofitting_dense_attention_models_with_chunk-indexed_sparse_attention/"
    t: "CISA: Retrofitting Dense Attention Models with Chunk-Indexed Sparse Attention"
  - u: "d-cut_adaptive_verification_depth_pruning_for_batched_speculative_decoding/"
    t: "D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding"
  - u: "dedit_iterative_draft_editing_for_speculative_decoding/"
    t: "DEdit: Iterative Draft Editing for Speculative Decoding"
  - u: "draft_in_parallel_condition_through_depth_adjacent_causal_injection_for_speculat/"
    t: "Draft in Parallel, Condition Through Depth: Adjacent Causal Injection for Speculative Decoding"
  - u: "early-bird_decoding_accelerating_diffusion_llms_with_learnable_block_sizes_and_p/"
    t: "Early-Bird Decoding: Accelerating Diffusion LLMs with Learnable Block Sizes and Parallel Sampling"
  - u: "echopress_query-agnostic_kv_cache_pruning_via_virtual_context_reconstruction/"
    t: "EchoPress: Query-Agnostic KV Cache Pruning via Virtual Context Reconstruction"
  - u: "harp_efficient_data_selection_for_finetuning_large_language_models/"
    t: "HARP: Efficient Data Selection for Finetuning Large Language Models"
  - u: "history_replays_itself_unleashing_long-context_capability_in_linear_attention/"
    t: "History Replays Itself: Unleashing Long-Context Capability in Linear Attention"
  - u: "integral_deltanet_improved_linear_attention_with_adaptive_memory_integration/"
    t: "Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration"
  - u: "kalman_delta_networks_uncertainty-aware_associative_memory/"
    t: "Kalman Delta Networks: Uncertainty-aware Associative Memory"
  - u: "kvpop_-_key-value_cache_compression_with_predictive_online_pruning/"
    t: "KVpop - Key-Value Cache Compression with Predictive Online Pruning"
  - u: "lazyflash_forward-dense_backward-sparse_attention_for_accelerated_long-context_f/"
    t: "LazyFlash: Forward-Dense, Backward-Sparse Attention for Accelerated Long-Context Fine-Tuning"
  - u: "learning_to_predict_distributions_over_weight_updates_for_test-time_adaptation/"
    t: "Learning to Predict Distributions over Weight Updates for Test-Time Adaptation"
  - u: "length-independent_state_tracking_under_a_parallel_scan/"
    t: "Length-Independent State Tracking Under a Parallel Scan"
  - u: "lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d/"
    t: "LiLiCorr: Lightweight Likelihood Correlation of Parallel Drafts for Speculative Decoding"
  - u: "litetopk_exploiting_the_curse_of_dimensionality_for_a_fused_indexer-topk_kernel_/"
    t: "LiteTopK: Exploiting the Curse of Dimensionality for a Fused Indexer-TopK Kernel in Long-Context Sparse Attention"
  - u: "llm-powertrace_a_dataset_of_time-resolved_gpu_power_traces_for_ai_compute/"
    t: "LLM-PowerTrace: A Dataset of Time-Resolved GPU Power Traces for AI Compute"
  - u: "loopspec_pipelined_self-speculative_decoding_for_looped_transformers/"
    t: "LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers"
  - u: "lt2_linear-time_looped_transformers/"
    t: "LT2: Linear-Time Looped Transformers"
  - u: "melinoe_fine-tuning_enables_memory-efficient_inference_for_mixture-of-experts_mo/"
    t: "MELINOE: Fine-Tuning Enables Memory-Efficient Inference for Mixture-of-Experts Models"
  - u: "msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100/"
    t: "MSA: Memory Sparse Attention for Efficient End-to-End Memory Model Scaling to 100M Tokens"
  - u: "on_the_spot_enhancing_speculative_decoding_for_diffusion_language_models_via_com/"
    t: "On the SPOT: Enhancing Speculative Decoding for Diffusion Language Models via Commit-Order Prediction"
  - u: "race_rope-aligned_attention_compression_based_on_query-key_activation_energies/"
    t: "RACE: RoPE-Aligned Attention Compression Based On Query-Key Activation Energies"
  - u: "sac_disaggregated_kv_cache_system_for_sparse_attention_llms_with_cxl/"
    t: "SAC: Disaggregated KV Cache System for Sparse Attention LLMs with CXL"
  - u: "scaling_parameter_and_context_in_attention_native_sparse_attention_from_mixture-/"
    t: "Scaling Parameter and Context in Attention: Native Sparse Attention from Mixture-of-Head"
  - u: "variable-width_transformers/"
    t: "Variable-Width Transformers"
item_total: 28
---

<!-- Auto-generated by src/gen_blog_index.py --lang en -->
# ⚡ LLM Efficiency

**🔬 ICLR2027** · **28** paper notes

📌 **Same area in other venues:** [🤖 AAAI2027 (7)](../../AAAI2027/llm_efficiency/index.md) · [🧠 NeurIPS2026 (106)](../../NeurIPS2026/llm_efficiency/index.md) · [💬 EMNLP2026 (12)](../../EMNLP2026/llm_efficiency/index.md) · [📷 CVPR2026 (8)](../../CVPR2026/llm_efficiency/index.md) · [🔬 ICLR2026 (171)](../../ICLR2026/llm_efficiency/index.md) · [💬 ACL2026 (23)](../../ACL2026/llm_efficiency/index.md)

🔥 **Top topics:** Model Compression ×3 · Diffusion Models ×2 · LLM ×2 · Compression ×2

**[BasisKV: Value Latents for Communication and Key Routing](basiskv_value_latents_for_communication_and_key_routing.md)**

:   BasisKV introduces a communication-aware, post-training low-rank KV cache method that jointly fits source-preserving low-rank factors against the complete tensor-parallel attention output so the same compressed Value latent simultaneously reduces Value-cache width, cuts AllGather communication, and assists sparse Key page routing—achieving up to $1.42\times$ end-to-end speedup on 8-GPU L40S tensor-parallel inference and $1.63\times$ attention-block ($1.25\times$ full-model) decode speedup at 128K context.

**[Canzona: A Unified, Asynchronous, and Load-Balanced Framework for Distributed Matrix-based Optimizers](canzona_a_unified_asynchronous_and_load-balanced_framework_for_distributed_matri.md)**

:   Canzona decouples logical optimizer-task assignment from physical parameter distribution through $\alpha$-balanced static partitioning for Data Parallelism and asynchronous micro-group scheduling for Tensor Parallelism, reconciling matrix-based optimizer atomicity with Megatron parallelism to achieve a 1.57× end-to-end speedup and 5.8× lower optimizer-step latency on Qwen3-32B across 256 GPUs without altering optimizer mathematics.

**[CISA: Retrofitting Dense Attention Models with Chunk-Indexed Sparse Attention](cisa_retrofitting_dense_attention_models_with_chunk-indexed_sparse_attention.md)**

:   CISA retrofits pretrained dense-attention LLMs into chunk-indexed sparse attention models without any gradient updates by combining tensor-parallel-local chunk representatives, prefill cross-position query sharing (QShare), and in-place paged execution in vLLM, delivering 2.29×–2.61× end-to-end serving throughput on Nemotron 3 Ultra at 1M context while keeping long-context and reasoning scores within 1.5 percentage points of dense attention.

**[D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding](d-cut_adaptive_verification_depth_pruning_for_batched_speculative_decoding.md)**

:   D-cut is a training-free, lossless pruning strategy for batched block-parallel speculative decoding that ranks draft positions across requests by prefix-product confidence and selects a runtime-adaptive verification budget from a startup latency table, lifting average high-concurrency speedup on DFlash (block 16) from $1.26\times$ to $1.65\times$ and reaching up to $3.04\times$ on MoE models.

**[DEdit: Iterative Draft Editing for Speculative Decoding](dedit_iterative_draft_editing_for_speculative_decoding.md)**

:   DEdit turns a parallel diffusion drafter into a shared-weight iterative bidirectional editor trained with confidence-based ProposalMix, leveraging correct future draft tokens to repair earlier errors and achieving 5.72× and 5.97× greedy speedups on Qwen3-4B and Qwen3-8B.

**[Draft in Parallel, Condition Through Depth: Adjacent Causal Injection for Speculative Decoding](draft_in_parallel_condition_through_depth_adjacent_causal_injection_for_speculat.md)**

:   This paper introduces DSpine, a parallel speculative drafter that injects gated adjacent causal conditioning at every backbone layer through a unified output-embedding transfer space and a parallel transition cache, unfolding token dependencies across network depth without sequential drafting steps and raising Qwen3-8B mean acceptance length from DFlash's 3.77 to 4.82 (+27.8%) with 23.3% higher SGLang serving throughput.

**[Early-Bird Decoding: Accelerating Diffusion LLMs with Learnable Block Sizes and Parallel Sampling](early-bird_decoding_accelerating_diffusion_llms_with_learnable_block_sizes_and_p.md)**

:   To eliminate the inference redundancy caused by fixed block sizes and static confidence thresholds in diffusion large language models (dLLMs), this paper introduces EB-Decode, a plug-in framework combining a learnable block size router (LBS) and a position-aware parallel sampler (LPS) that achieves $3.53\text{--}18.76\times$ higher throughput than vanilla decoding (up to $1.58\times$ over Fast-dLLM) without modifying pretrained weights.

**[EchoPress: Query-Agnostic KV Cache Pruning via Virtual Context Reconstruction](echopress_query-agnostic_kv_cache_pruning_via_virtual_context_reconstruction.md)**

:   EchoPress is a training-free, query-agnostic KV cache pruning method that approximates KVzip's context reconstruction scores directly from RoPE-shifted prefill queries and keys, then performs a single exact first-chunk reconstruction to build per-request, per-layer, per-KV-head quantile calibration maps—matching or exceeding KVzip accuracy at 50%–90% eviction while reducing compression overhead by 1.7–19.6× across 4K–128K contexts.

**[HARP: Efficient Data Selection for Finetuning Large Language Models](harp_efficient_data_selection_for_finetuning_large_language_models.md)**

:   This paper introduces HARP (Hierarchical Active Region Pruning), a train-based data selection framework that organizes fine-tuning pools into a node–leaf hierarchy, evaluates only representative leaves with empirical Bayes shrinkage, and dynamically selects an optimal prefix via conservative or expansive domain envelopes—achieving 64.2% mean accuracy across 36 settings while using roughly 9× fewer examples than 10k-budget baselines and 75× fewer than full fine-tuning.

**[History Replays Itself: Unleashing Long-Context Capability in Linear Attention](history_replays_itself_unleashing_long-context_capability_in_linear_attention.md)**

:   NoteBank is a training-free, plug-and-play sparse episodic memory that decouples long-term evidence storage from recurrent computation using only the backbone's native features for writing, addressing, and forward replay, lifting 1M-token Gated DeltaNet RULER retrieval accuracy from 1.7% to 70.3% with $\le 0.025\%$ added analytical FLOPs and ~1/2,600 the persistent storage of a matched full-MHA KV cache.

**[Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration](integral_deltanet_improved_linear_attention_with_adaptive_memory_integration.md)**

:   Integral DeltaNet augments fast-updating delta-rule linear attention with a slower integral state that maintains a channel-wise weighted history of past delta states and combines both through an input-dependent readout, delivering consistent gains over KDA and GDN-2 in language modeling, long-context retrieval, and length extrapolation at 340M and 1.3B scales while retaining hardware-efficient chunkwise parallel training.

**[Kalman Delta Networks: Uncertainty-aware Associative Memory](kalman_delta_networks_uncertainty-aware_associative_memory.md)**

:   This paper introduces Kalman Delta Networks (KDNs), formulating linear-attention associative memory as a linear-Gaussian state-space model whose memory uncertainty is tracked via scan-parallel diagonal or isotropic Kalman filtering to adaptively set the write gain, outperforming KDA, GDN-2, and Mamba-3 at 750M and 1.3B pretraining scales.

**[KVpop - Key-Value Cache Compression with Predictive Online Pruning](kvpop_-_key-value_cache_compression_with_predictive_online_pruning.md)**

:   KVpop is a sparse-attention retrofit that trains lightweight per-head importance scorers at the eviction boundary using future-attention targets computed via a training-only transposed-attention pass, and supports delayed mLSTM scoring to leverage near-future window context, preserving 97% and 100% of dense mathematical reasoning accuracy on Qwen3-4B and Qwen3-8B at 88% KV cache compression.

**[LazyFlash: Forward-Dense, Backward-Sparse Attention for Accelerated Long-Context Fine-Tuning](lazyflash_forward-dense_backward-sparse_attention_for_accelerated_long-context_f.md)**

:   LazyFlash accelerates long-context LLM fine-tuning by keeping the forward attention pass bit-exact dense while sparsifying only the tiled FlashAttention backward pass through gradient-norm block budgets and unbiased importance sampling, matching or surpassing dense training quality with up to 5.72× attention-backward and 1.66× end-to-end training speedups.

**[Learning to Predict Distributions over Weight Updates for Test-Time Adaptation](learning_to_predict_distributions_over_weight_updates_for_test-time_adaptation.md)**

:   This paper introduces query-conditioned distributional hypernetworks that predict a probability distribution over LoRA weight updates from a single input query using a differentiable Monte Carlo objective, outperforming deterministic hypernetworks even with the predicted mean update (by up to 11.8 percentage points macro accuracy across 7 benchmarks) while enabling test-time scaling through weight-space sampling.

**[Length-Independent State Tracking Under a Parallel Scan](length-independent_state_tracking_under_a_parallel_scan.md)**

:   This paper proves that under finite-precision perturbations, affine recurrences (SSMs, linear attention, gated linear RNNs) can realize at most definite automata with length independence, and introduces the Neural Finite-State Machine (NFSM), a nonaffine parallel-scan recurrence over discrete transition tables that achieves certified zero-error tracking across algebraic groups, monoids, and textual benchmarks.

**[LiLiCorr: Lightweight Likelihood Correlation of Parallel Drafts for Speculative Decoding](lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d.md)**

:   To fix the incoherence of diffusion-style parallel drafters (such as DFlash) trained only on per-position marginals, LiLiCorr runs a single lightweight pass over the top-$K$ candidates at every slot to produce context-aware `out`/`in` vectors and batched cosine compatibility scores, raising acceptance length by 7–19% with only ~3% latency overhead and achieving the highest throughput in 63 of 72 benchmark and concurrency settings.

**[LiteTopK: Exploiting the Curse of Dimensionality for a Fused Indexer-TopK Kernel in Long-Context Sparse Attention](litetopk_exploiting_the_curse_of_dimensionality_for_a_fused_indexer-topk_kernel_.md)**

:   Exploiting the score concentration induced by the curse of dimensionality, this paper introduces **LiteTopK**, a fused sample-filter-select Indexer-TopK kernel that avoids materializing the full score matrix in HBM, and **LiteDSA**, a grouped sparse-attention kernel that reuses overlapping KV loads across neighboring queries, achieving up to $1.49\times$ end-to-end 1M-context prefill speedup and ~11× auxiliary memory reduction on eight B200 GPUs with 100% Top-$k$ recall.

**[LLM-PowerTrace: A Dataset of Time-Resolved GPU Power Traces for AI Compute](llm-powertrace_a_dataset_of_time-resolved_gpu_power_traces_for_ai_compute.md)**

:   This paper introduces LLM-PowerTrace, an open dataset of 100-ms per-GPU power traces across 1,788 LLM fine-tuning runs and 405 inference serving runs paired with full configuration metadata, along with grid-facing dynamic metrics and power/energy scaling laws that predict unseen inference regimes within 1.3%–6.1% median error.

**[LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers](loopspec_pipelined_self-speculative_decoding_for_looped_transformers.md)**

:   LoopSpec is a training-free pipelined self-speculative decoding framework for Looped Transformers that drafts future tokens from early recurrent states, adds a gated residual second proposal from deeper states with lossless cascade verification and closed-form optimal depth selection, and achieves up to 6.83× lossless decoding speedup across diverse Looped Transformers.

**[LT2: Linear-Time Looped Transformers](lt2_linear-time_looped_transformers.md)**

:   LT2 replaces quadratic softmax attention in Looped Transformers with linear, sparse, and depth-interleaved hybrid subquadratic mixers paired with per-loop residual gating, SDPA output gating, and a three-stage post-hoc distillation recipe, matching or surpassing full-attention Looped Transformers at 1.3B scale while delivering 3x-5.7x higher long-context decode throughput.

**[MELINOE: Fine-Tuning Enables Memory-Efficient Inference for Mixture-of-Experts Models](melinoe_fine-tuning_enables_memory-efficient_inference_for_mixture-of-experts_mo.md)**

:   MELINOE fine-tunes MoE routers before deployment using a differentiable cache simulation loss and a rank matching loss, then pairs the reshaped model with a lightweight prompt-conditioned activation predictor and INT4 GPU-resident caching to concentrate per-sequence expert usage, achieving 1.2–3× higher throughput than efficient offloading baselines and up to 14.7× over transfer-heavy baselines while matching or improving downstream accuracy.

**[MSA: Memory Sparse Attention for Efficient End-to-End Memory Model Scaling to 100M Tokens](msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100.md)**

:   This paper introduces Memory Sparse Attention (MSA), an end-to-end trainable latent memory framework combining upper-layer document-level sparse routing, chunk-wise KV compression, document-wise RoPE, and a tiered Memory Parallel inference engine to scale LLM memory linearly to 100M tokens on 2×A800 GPUs with under 9% degradation from 16K to 100M tokens.

**[On the SPOT: Enhancing Speculative Decoding for Diffusion Language Models via Commit-Order Prediction](on_the_spot_enhancing_speculative_decoding_for_diffusion_language_models_via_com.md)**

:   This paper introduces SPOT, a 0.62M-parameter commit-order drafter paired with shared-Gumbel coupled-noise verification, and SPOT-Sets for dynamic threshold decoding, reducing SDAR-8B target forwards by up to 6.8× and reaching up to 3.4× standard decoding throughput (7.9× on average atop dynamic threshold decoding) while transferring zero-shot across six diffusion language models.

**[RACE: RoPE-Aligned Attention Compression Based On Query-Key Activation Energies](race_rope-aligned_attention_compression_based_on_query-key_activation_energies.md)**

:   RACE is a post-training head-dimension compression method that proves coordinate selection commutes with pretrained RoPE if and only if complete rotary pairs are retained, ranks those pairs by joint Q/K activation energy, and folds the reduced Q/K and SVD-compressed V subspaces into the projection weights—cutting total inference FLOPs by 47.8% and boosting throughput by 1.79x at 50% KV-cache retention and 256K context without runtime reconstruction or custom kernels.

**[SAC: Disaggregated KV Cache System for Sparse Attention LLMs with CXL](sac_disaggregated_kv_cache_system_for_sparse_attention_llms_with_cxl.md)**

:   This paper introduces SAC, the first CXL-based disaggregated KV cache system tailored for sparse attention LLMs, which exploits CXL's cache-line-granularity load/store semantics to fetch only the required per-layer top-$k$ KV entries on demand during decoding, delivering 2.1× higher throughput, 9.7× lower TTFT, and 1.8× lower TBT than RDMA-based baselines on DeepSeek-V3.2.

**[Scaling Parameter and Context in Attention: Native Sparse Attention from Mixture-of-Head](scaling_parameter_and_context_in_attention_native_sparse_attention_from_mixture-.md)**

:   This paper introduces **NAMOH**, an architecture-native sparse attention mechanism that routes each token to $K$ of $H$ heads before QKV projection so that each head stores and attends only to its assigned subsequence, scaling KV access down by $K^2/H$ while pairing with head-relative RoPE to outperform both matched-total-parameter full attention and matched-active-parameter dense baselines across general and 32K long-context benchmarks.

**[Variable-Width Transformers](variable-width_transformers.md)**

:   This paper challenges the constant-width assumption in Transformer language models by proposing an $\times$-shaped variable-width architecture (`><former`) with parameter-free residual carry-forward, consistently beating parameter-matched uniform baselines from 200M dense to 3B/1B MoE models while reducing loss-matched FLOPs by 22% and KV cache memory/I/O by 15%.

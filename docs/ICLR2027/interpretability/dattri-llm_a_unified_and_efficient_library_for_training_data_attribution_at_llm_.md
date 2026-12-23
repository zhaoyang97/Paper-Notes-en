---
title: >-
  [Paper Note] dattri-LLM: A Unified and Efficient Library for Training Data Attribution at LLM Scale
description: >-
  [ICLR 2027][Interpretability][Training Data Attribution] dattri-LLM unifies LLM-scale gradient-based training data attribution with FLOP-aware factorized/materialized routing and non-invasive autograd hooks, achieving 3.2x average speedup and scaling to 110B models on four H200 GPUs.
tags:
  - ICLR 2027
  - Interpretability
  - Training Data Attribution
  - Influence Functions
  - Online Data Selection
date: 2026-12-19
content_hash: 3128976a022d0db7
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/dattri-llm_a_unified_and_efficient_library_for_training_data_attribution_at_llm_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/dattri-llm_a_unified_and_efficient_library_for_training_data_attribution_at_llm_/) for clean math rendering, diagrams, and cross-venue search.

# dattri-LLM: A Unified and Efficient Library for Training Data Attribution at LLM Scale

**Conference**: ICLR 2027  
**arXiv**: [2609.38767](https://arxiv.org/abs/2609.38767)  
**OpenReview**: [https://openreview.net/forum?id=ZNW5wy0IXR](https://openreview.net/forum?id=ZNW5wy0IXR)  
**Code**: [https://github.com/TRAIS-Lab/dattri-llm](https://github.com/TRAIS-Lab/dattri-llm)  
**Area**: Interpretability  
**Keywords**: Training Data Attribution, Large Language Models, Influence Functions, FLOP-Aware Routing, Online Data Selection  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/dattri-llm_a_unified_and_efficient_library_for_training_data_attribution_at_llm_/](https://en.papernotes.org/ICLR2027/interpretability/dattri-llm_a_unified_and_efficient_library_for_training_data_attribution_at_llm_/)  

## TL;DR
dattri-LLM is a unified systems library for LLM-scale training data attribution that pairs exact factorized/materialized gradient routing with non-invasive autograd capture and extensible callback APIs, delivering a 3.2x average throughput speedup and scaling multiple attribution methods to 110B-parameter models across four H200 GPUs.

## Background & Motivation
Training data attribution (TDA) estimates how individual training examples influence a model's predictions, underpinning model debugging, data valuation, and online data selection. Scalable gradient-based estimators—spanning TracIn, TRAK, LESS, K-FAC/EK-FAC influence functions, and AdamW-Influence—differ in mathematical formulation yet rely on the same computational primitives: collecting per-example gradients, applying dimensionality reduction or preconditioning, and computing pairwise inner products.

Executing these primitives at large language model (LLM) scale runs into three coupled systems bottlenecks: efficiency, compatibility, and extensibility. Explicitly materializing billion-entry per-example gradients is prohibitive, yet keeping gradients in factorized input-activation and output-gradient form is not universally optimal either—its cost flips relative to materialization depending on layer width, sequence length, and projection dimension. Meanwhile, existing LLM attribution libraries such as Kronfluence, LogIX, and Bergson either lock into fixed representations, omit FSDP sharding, or require patched trainers and custom training loops, leaving users without a clean way to instrument unmodified training pipelines (HuggingFace Trainer, TRL, OLMo) or intervene on gradients during training.

This paper addresses all three gaps by organizing LLM-scale TDA around a single, algebraically exact gradient abstraction. **Core idea: represent per-example gradients in interchangeable exact factorized and materialized forms selected per layer and operation via a FLOP-aware cost model, while using non-invasive autograd hooks and two extension interfaces (`Attributor` and `HookManagerCallback`) to attach both offline attribution and online gradient interventions to unmodified distributed training loops.**

## Method

### Overall Architecture
dattri-LLM is structured into four tiers: an external dependency tier built on PyTorch (autograd hooks, DDP/FSDP) and base random projectors from `dattri`; a gradient tier defining the `Gradient` object and shared routed kernels; an attribution tier housing `GradientStreamer`, `AttributionScore`, configuration, and capture callbacks; and an entry API offering both a closed-loop `Attributor` (taking a model, training set, and query set to return scores) and an open-loop `HookManager` (wrapping any external `.backward()` training loop inside `with hm.collect():`).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["External Training Loop / Frozen Checkpoint<br/>(HF Trainer / TRL / OLMo / DDP / FSDP)"] --> B["Non-Invasive Gradient Capture & Sharded Storage<br/>HookManager infers steps & shards per rank"]
    B --> C["Unified Gradient Postprocessing<br/>Factor Projection / Masks / Optimizer Preconditioning"]
    C --> D["Dual Exact Gradient Representations & FLOP Routing<br/>Per-layer, per-op factorized vs. materialized dispatch"]
    D -->|Offline or Online Attribution| E["Dual Extension Points: Attributor<br/>TracIn / K-FAC / EK-FAC / AdamW-Inf."]
    D -->|Training-Time Intervention| F["Dual Extension Points: HookManagerCallback<br/>Offload Caching / Online Data Selection"]
```

### Key Designs

**1. Non-Invasive Gradient Capture & Sharded Storage: Instrumenting Unmodified Training Loops**

To eliminate framework-specific trainer patches, `HookManager` attaches forward and full backward autograd hooks to selected modules so users simply enclose existing calls like `trainer.train()` or `trainer.fit()` in `with hm.collect():`. Because the library never owns the training loop, it detects step boundaries solely from hook traffic—tracking which hooked modules participated in the current forward pass and waiting for all of them to finish backward—while cleanly handling conditional control flow, weight tying (tracked as separate virtual layers), and gradient checkpointing (matching recomputed forward passes to their backward passes without double-counting). Under DDP, local per-parameter hooks fire prior to all-reduce; under FSDP, an end-of-backward autograd callback signals step completion. Each rank hooks its local shard and writes content-hashed records to its own subdirectory, and the storage manager merges per-rank indexes atomically at read time so distributed capture reproduces single-device gradients. For attribution at a fixed checkpoint outside training, an optional `invasive_linear_io` mode skips unused weight-gradient computation entirely to cut memory and wall-clock time.

**2. Unified Gradient Postprocessing: Factor-Space Reduction and Optimizer Preconditioning**

Rather than buffering full raw gradients before compression, dattri-LLM applies dimensionality reduction and optimizer preconditioning directly inside the backward hook. Dimensionality reduction supports three mechanisms: factor projection applies separate random matrices to the input and output factors, preserving the factorized structure so downstream Kronecker-factored methods work unchanged; materialized projection maps flattened gradients directly (supporting normalization layers whose gradients are elementwise products rather than outer products, as well as TRAK-style workflows); and a random coordinate mask $\mathcal{M}$ gathers a fixed subset of weight-gradient entries directly from the factors without ever forming the full matrix. Because Adam/AdamW moment scaling is coordinate-wise nonlinear and does not commute with coordinate-mixing random projections, optimizer-aware methods such as LESS and AdamW-Influence pair naturally with coordinate masks: `HookManager` reads the training optimizer's live moment states, recovers the selected coordinates from the factors, and maps them through the optimizer update rule before buffering, supporting every coordinate-wise optimizer in `torch.optim` through one kernel.

**3. Dual Exact Gradient Representations & FLOP-Aware Routing: Lossless Dispatch Across Regimes**

Across linear, convolutional, transposed convolutional, embedding, and normalization layers, dattri-LLM defines a canonical unfolding that reshapes parameters into $W \in \mathbb{R}^{N_o \times N_i}$ and expresses the per-example gradient over $T$ positions either as a materialized dense matrix $\mathrm{D}W = g a^\top$ or as the exact factor pair $(a, g)$:

$$\gamma := \operatorname{vec}(\mathrm{D}W) = \sum_{t=1}^{T} a_t \otimes g_t$$

Using the Kronecker inner-product identity, exact pairwise inner products between two batches of sizes $B_1$ and $B_2$ can be evaluated directly from factors in $O(B_1 B_2 T^2 (N_i + N_o))$ operations, or by materializing gradients first in $O((B_1 + B_2) T N_i N_o + B_1 B_2 N_i N_o)$ operations. Storage favors factorization precisely when $T < N_i N_o / (N_i + N_o)$. Consequently, unprojected wide layers and short sequences favor factorized execution, whereas long sequences, large comparison batches, or factor-projected layers (where $N_i, N_o$ shrink to $k_a, k_g$) favor materializing compact $k_g \times k_a$ matrices. dattri-LLM evaluates this FLOP cost model per layer and per operation (cross-Gram matrices, norms, and Kronecker statistics) to choose the cheaper route dynamically. Because both routes are algebraically identical, routing accelerates execution with zero extra approximation error, and retaining the token axis naturally enables exact token-level attribution decomposition.

**4. Dual Extension Points: Decoupling Attribution Algorithms from Training-Time Applications**

To make both new attribution estimators and training-time interventions concise to implement, the library exposes two abstract base classes over the same capture path. Subclassing `Attributor` consumes a uniform `(step, gradient, hashes)` stream from `GradientStreamer` and composes routed gradient primitives; `GradientStreamer` abstracts away live on-the-fly execution versus disk-backed store replay, exposing only whether the source is re-iterable (required by two-pass estimators such as K-FAC/EK-FAC). Built-in TracIn, LESS, K-FAC, EK-FAC, data-value embeddings, and AdamW-Influence all use this interface. Subclassing `HookManagerCallback` exposes per-step capture events to inspect or mutate training state—for instance, `OffloadCallback` merges gradient-accumulation micro-batches into atomic step records, while `DataSelectionCallback` scores each batch against a validation target and edits `param.grad` before `optimizer.step()`.

### A Worked Example
In the paper's online data-selection case study (§5), fine-tuning Llama-3.2-1B on Alpaca for the SAMSum summarization target requires just three integration steps with no edits to the training loop: instantiate `DataSelectionCallback` with the target validation loader and a bottom-50% drop threshold; attach it to a `HookManager`; and wrap the existing forward, backward, and `optimizer.step()` loop inside `with hm.collect():`. After each backward pass, the hooks reuse the training pass's factors to compute GradDot scores against a SAMSum validation example (either aggregated globally or ranked per layer), and the callback subtracts the dropped examples' gradient contributions from `param.grad` prior to the optimizer update (coordinating collectives automatically under DDP/FSDP). Switching from full-parameter fine-tuning to LoRA changes only the layer selector so hooks target the adapters.

## Key Experimental Results

### Main Results
End-to-end attribution throughput on four H200 GPUs (141 GB each) across the Qwen family (0.5B–110B), attributing 512 WikiText-103 sequences of length 512 in bf16 with $k_a = k_g = 64$ factor projection where supported (Table 1; per-device batch size in parentheses):

| Method | Library | 0.5B (seq/s) | 7B (seq/s) | 32B (seq/s) | 110B (seq/s) |
|--------|---------|--------------|------------|-------------|--------------|
| GradDot | dattri-LLM | **613** (128) | **110** (32) | **22.0** (8) | **6.9** (4) |
| GradDot | Bergson | 68.8 (64) | 39.8 (32) | 14.3 (8) | 4.9 (4) |
| GradDot | Kronfluence | 177 (64) | 41.5 (16) | OOM | OOM |
| GradDot | LogIX | 65.8 (128) | 34.7 (32) | 10.4 (8) | OOM |
| K-FAC | dattri-LLM | **375** (128) | **92.2** (32) | **16.8** (8) | **5.9** (4) |
| K-FAC | LogIX | 61.0 (128) | 32.6 (32) | 9.7 (8) | OOM |
| K-FAC | Bergson / Kronfluence | 2.8 / 9.9 | 0.8 / OOM | OOM / OOM | OOM / OOM |
| EK-FAC | dattri-LLM | **337** (128) | **83.9** (32) | **16.1** (8) | **5.6** (4) |
| EK-FAC | LogIX | 49.9 (128) | 24.2 (32) | 6.9 (8) | OOM |
| EK-FAC | Bergson / Kronfluence | 2.9 / 8.3 | 0.5 / OOM | OOM / OOM | OOM / OOM |

Attribution fidelity (mean query-wise Spearman $\rho$ against trajectory-specific leave-one-out retraining, TSLOO, over 64 validation queries) and attribution time $t_{\text{attr}}$ on one B200 (183 GB, fp32), with OLMo-3-7B captured directly from the unmodified OLMo-core `fit()` call (Table 2):

| Library & Method | GPT-2 (124M) $\rho$ / Time | Qwen2.5-1.5B $\rho$ / Time | OLMo-3-7B $\rho$ / Time |
|------------------|----------------------------|----------------------------|-------------------------|
| dattri-LLM AdamW-inf. (full) | **0.845** / 1137 s | OOM | OOM |
| dattri-LLM AdamW-inf. ($k=8192$) | 0.762 / 28 s | **0.639** / 103 s | **0.633** / 170 s |
| dattri-LLM AdamW-inf. ($k=512$) | 0.680 / 10 s | 0.526 / 51 s | 0.437 / 73 s |
| dattri-LLM EK-FAC ($k_a=k_g=64$) | 0.699 / 15 s | 0.420 / 50 s | 0.303 / 126 s |
| dattri-LLM EK-FAC (full) | 0.664 / 17 s | 0.434 / 447 s | 0.402 / 3444 s |
| Bergson MAGIC | 0.833 / 1265 s | OOM | OOM |
| Bergson SOURCE | 0.773 / 846 s | 0.275 / 28026 s | Disk limit |
| Bergson TrackStar | 0.523 / 34 s | 0.332 / 289 s | 0.374 / 368 s |
| Bergson EK-FAC | 0.681 / 171 s | 0.432 / 4560 s | OOM |

### Ablation Study
Summary of routing ablations (Pythia-410M, A40, fp32, full-dim GradDot), weight-gradient-free capture (Pythia-410M, L40S), and online data selection (Llama-3.2-1B Alpaca→SAMSum, 3 seeds):

| Config | Key Metric | Note |
|--------|------------|------|
| FLOP-aware adaptive routing | Within $\le 2.8\%$ of faster fixed route | Lowest or tied peak GPU memory across all $T \in [32, 2048]$ |
| Always-materialized ($32 \le T \le 512$) | 16%–50% slower; 4.8× memory at $T=32$ | Materialization overhead dominates at short sequence lengths |
| Always-factorized ($T=2048$) | ~17% slower than adaptive | $O(T^2)$ token-pair inner products become the bottleneck |
| Weight-gradient-free (`invasive_linear_io`) | 1.07×–1.19× speedup; up to 4.5 GB saved | Skips unused parameter gradients during frozen-checkpoint attribution |
| Online data selection (Full SFT, Layer-Wise) | Test PPL **5.11** (vs. 6.31 Full-Training) | 146 ms/step (89 ms standard), ~5% faster than dedicated code (154 ms) |
| Online data selection (LoRA SFT, Layer-Wise) | Test PPL **4.87** (vs. 6.31 Full-Training) | Restricts hooks to LoRA adapters only; prevents source overfitting |

### Key Findings
- **Throughput and memory scaling**: Across evaluated methods and projection regimes, dattri-LLM averages **3.2×** the throughput of the fastest competing library. On K-FAC and EK-FAC with matched projection and batch sizes, it averages **3.8×** LogIX's throughput across 0.5B–32B (up to 6.8× at 0.5B). At batch size 1 on Qwen-3B, dattri-LLM uses 12.9 GB for K-FAC/EK-FAC—just 17.5%–20.9% of Kronfluence's and 14.2% of Bergson's memory—and is the only library that scales all three methods to 110B (476 GB aggregate across four H200s).
- **Fidelity–cost Pareto frontier**: On GPT-2, full-dimensional AdamW-Influence reaches $\rho = 0.845$ versus MAGIC's $0.833$ in less time. At 1.5B and 7B, averaging ten disjoint coordinate masks ($k=8192$) achieves $\rho = 0.639$ and $0.633$, substantially outperforming EK-FAC and TrackStar while scaling cleanly to OLMo-3-7B inside the unmodified OLMo-core trainer.
- **Zero-extra-forward online data selection**: Capturing factors directly from the training backward pass reproduces the perplexity gains of per-layer online data selection while running ~5% faster than the dedicated implementation of Hu et al. (2026), which requires an extra forward pass.

## Highlights & Insights
- **Lossless speedup via algebraically exact routing**: Instead of trading attribution accuracy for speed, dattri-LLM treats factorized versus materialized execution as a per-layer, per-operation FLOP optimization problem that handles both wide unprojected layers and small projected factors seamlessly; this pattern transfers directly to other per-example-gradient workloads such as DP-SGD gradient clipping.
- **Coordinate masks bridge compression and nonlinear optimizer states**: Because AdamW's coordinate-wise scaling does not commute with random projections, gathering masked coordinates directly from factors preserves coordinate identity while avoiding dense gradient construction, enabling scalable trajectory attribution on 7B models.
- **One capture abstraction for offline caching and online intervention**: Inferring step boundaries purely from autograd hooks cleanly decouples gradient collection from training frameworks, allowing the same `with hm.collect():` context to power both post-hoc store-then-attribute workflows and live gradient editing.

## Limitations & Future Work
- **Coverage gaps and full-dimensional trajectory memory limits**: Custom trainable modules outside the canonical unfolding families fall back to batch-level parameter-gradient hooks without per-example factorization. Moreover, full-dimensional AdamW-Influence still runs out of GPU memory at 1.5B+ on a single 183 GB B200, leaving large-scale trajectory attribution reliant on coordinate-mask approximations.
- **Analytical FLOP heuristic rather than hardware-calibrated routing**: The router relies on operation counts without explicitly modeling memory bandwidth, Tensor Core utilization, or communication overlap; although it stays within 2.8% of the faster fixed route on an A40, lightweight profiling calibration could improve dispatch on heterogeneous accelerators.
- **Long-context and multi-node scaling remain untested**: Throughput benchmarks focus on 512-token sequences and single-node 4× H200 FSDP; evaluating 8K–128K context lengths and multi-node tensor/pipeline parallelism is an important next step.

## Related Work & Insights
- **vs Kronfluence**: Kronfluence supports distributed K-FAC/EK-FAC and uses a cost model, but it always materializes full query gradients and lacks factor projection, hitting OOM at 14B+. dattri-LLM adds factor projection, per-op exact routing, and broader method coverage, cutting 3B curvature memory to ~18%–21% of Kronfluence and scaling to 110B.
- **vs LogIX**: LogIX captures projected gradients via patched HuggingFace/Lightning trainers and supports DDP without FSDP. dattri-LLM requires no trainer modifications, supports FSDP sharding, and still runs 3.8× faster on average for projected K-FAC/EK-FAC across 0.5B–32B.
- **vs Bergson**: Bergson offers gradient stores, MAGIC/SOURCE/TrackStar, and HuggingFace Trainer logging callbacks, but its callbacks cannot modify training state, its curvature methods incur heavy memory overhead, and trajectory methods cannot wrap external trainers like OLMo-core. dattri-LLM provides stateful training-time callbacks and substantially higher curvature throughput.

## Rating
- Novelty: ⭐⭐⭐⭐ Systematically unifies exact dual-representation FLOP routing, factor-space optimizer masking, and non-invasive autograd capture for LLM-scale TDA.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation spanning 0.5B–110B scaling, TSLOO counterfactual fidelity across three model families, routing/capture ablations, and online data selection.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear architectural decomposition, well-grounded complexity analysis, and thorough appendix documentation of layer unfoldings and experimental protocols.
- Value: ⭐⭐⭐⭐⭐ Significantly lowers the systems barrier for attributing and curating data in 70B–110B LLMs, making it a high-impact open-source infrastructure contribution.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Interaction-Aware Influence Functions for Group Attribution](interaction-aware_influence_functions_for_group_attribution.md)
- [\[ICLR 2027\] LLM Priors and the Direction of Ignorance](llm_priors_and_the_direction_of_ignorance.md)
- [\[AAAI 2026\] LLM Circuit Analyses Are Consistent Across Training and Scale](../../AAAI2026/interpretability/llm_circuit_analyses_consistent_across_training_and_scale.md)
- [\[ICLR 2027\] Causal and Interpretable Structures in LLM Compositional Tasks](causal_and_interpretable_structures_in_llm_compositional_tasks.md)
- [\[ICLR 2026\] Learning to Weight Parameters for Training Data Attribution](../../ICLR2026/interpretability/learning_to_weight_parameters_for_training_data_attribution.md)

</div>

<!-- RELATED:END -->

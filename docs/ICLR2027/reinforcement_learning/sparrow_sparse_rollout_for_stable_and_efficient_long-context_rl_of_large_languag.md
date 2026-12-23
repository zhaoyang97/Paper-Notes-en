---
title: >-
  [Paper Note] Sparrow: Sparse Rollout for Stable and Efficient Long-context RL of Large Language Models
description: >-
  [ICLR 2027][Reinforcement Learning][Sparse Rollout] Sparrow stabilizes and accelerates long-context RLVR via 5th-percentile tail acceptance-rate scheduling and rollout-only LoRA distillation, achieving 1.48x-2.41x rollout speedups across Qwen3 thinking models.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Sparse Rollout
  - Long-Context RL
  - Sparse Attention
  - On-Policy Distillation
date: 2026-12-19
content_hash: 48ccdc17226f5bf7
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/sparrow_sparse_rollout_for_stable_and_efficient_long-context_rl_of_large_languag/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/sparrow_sparse_rollout_for_stable_and_efficient_long-context_rl_of_large_languag/) for clean math rendering, diagrams, and cross-venue search.

# Sparrow: Sparse Rollout for Stable and Efficient Long-context RL of Large Language Models

**Conference**: ICLR 2027  
**arXiv**: [2606.08446](https://arxiv.org/abs/2606.08446)  
**Code**: [https://github.com/Infini-AI-Lab/Sparrow](https://github.com/Infini-AI-Lab/Sparrow)  
**Area**: Reinforcement Learning  
**Keywords**: Sparse Rollout, Long-Context RL, Sparse Attention, Actor-Policy Mismatch, On-Policy Distillation  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/sparrow_sparse_rollout_for_stable_and_efficient_long-context_rl_of_large_languag/](https://en.papernotes.org/ICLR2027/reinforcement_learning/sparrow_sparse_rollout_for_stable_and_efficient_long-context_rl_of_large_languag/)  

## TL;DR
Sparrow identifies lower-tail per-token distribution mismatch as the true driver of sparse-rollout collapse in long-context RLVR, and introduces 5th-percentile dynamic sparsity scheduling plus rollout-only online LoRA distillation (DistillSparse) to achieve 1.48×–2.41× rollout speedups across Qwen3 thinking models (1.7B–14B) while matching dense-rollout convergence.

## Background & Motivation
Reinforcement Learning with Verifiable Rewards (RLVR) has unlocked strong mathematical reasoning and coding capabilities in large language models (LLMs), yet training costs remain dominated by long chain-of-thought (CoT) rollout generation, which accounts for over 70%—and up to 90%—of per-step wall-clock time under 37K-token contexts. Existing acceleration paradigms leave this core bottleneck intact: asynchronous RL systems (e.g., AReaL, PipelineRL) eliminate pipeline bubbles without shrinking the underlying autoregressive decoding workload; model quantization reduces weight-loading cost rather than the quadratic KV-cache memory traffic that dominates long generations; and speculative decoding degrades under large RL rollout batches due to heavy verification overhead and single-epoch training where past-epoch drafts are unavailable. Block-sparse attention directly reduces decoding KV memory growth from $\mathcal{O}(L_{\text{out}}^2)$ to $\mathcal{O}(K L_{\text{out}})$, making it a natural candidate to accelerate rollouts when training dense-attention policies.

In practice, however, replacing dense rollouts with sparse attention introduces a brittle stability–efficiency tradeoff: aggressive sparsity triggers severe training collapse (marked by shrinking response lengths and reward degradation), whereas lenient sparsity yields negligible speedup. The authors rule out two common misconceptions behind this collapse. First, insufficient rollout reward is not the root cause—even when oversampling 16 trajectories and filtering the top 8 raises sparse rollout rewards well above the dense baseline, dense-policy training still fails to recover. Second, standard off-policy alignment algorithms such as Truncated Importance Sampling (TIS) and rejection sampling (Jackpot) cannot stabilize aggressive sparse rollouts on their own, because sparse attention induces actor–policy KL divergences orders of magnitude larger than conventional staleness (e.g., 64× staleness).

Sparrow reframes the problem around the shape of per-token sparse-to-dense distribution mismatch. Even under aggressive sparsity budgets that cause collapse, the vast majority of generated tokens remain nearly identical to the dense policy; instability is driven by a small lower tail of badly misaligned tokens, which makes average alignment metrics too skewed to distinguish stable from unstable runs. **Core idea: monitor the 5th-percentile per-token acceptance rate as a scale-invariant stability criterion, maintain it above a consistent threshold (~0.86) across the entire trajectory via dynamic sparsity scheduling and an eFLOPs-optimal page size, and further push sparsity efficiency through rollout-only online LoRA distillation (DistillSparse).**

## Method

### Overall Architecture
Sparrow turns sparse-rollout, dense-policy RL from ad hoc tuning into a principled four-stage pipeline. Given long-context prompts and a dense policy to optimize, Sparrow first profiles per-token sparse-to-dense alignment across 2K-token sequence-length bins using the 5th-percentile acceptance rate. It then constructs a dynamic sparsity schedule that widens the KV budget as generation lengthens to hold tail alignment above the stability threshold, selects the Pareto-optimal block granularity via an additive compute-and-memory eFLOPs cost model, and optionally attaches a rollout-only LoRA adapter (DistillSparse) trained via on-policy distillation using already-computed dense log-probabilities to unlock even tighter sparsity budgets without contaminating dense policy weights.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Long-Context Prompts + Dense Policy"] --> B["Tail Acceptance-Rate Metric<br/>5th-percentile α across 2K length bins"]
    B --> C["Dynamic Sparsity Scheduling<br/>Expand KV budget with length to keep α ≥ 0.86"]
    C --> D["Cost Model & Page-Size Optimization<br/>eFLOPs Pareto search selects page size 16"]
    D --> E["Sparse Rollout Generation"]
    E --> F["Dense Policy Update<br/>FSDP dense log-probs + TIS/PPO"]
    E -.->|Reuse trajectories & dense log-probs| G["Online LoRA Distillation (DistillSparse)<br/>Freeze base weights, update rollout-only LoRA"]
    G -.->|Tighter sparse-dense alignment| E
    F --> H["Stable Dense Long-Context Policy"]
```

### Key Designs

**1. Tail Acceptance-Rate Metric: Capturing Misaligned Tokens Beyond Skewed Averages**

To quantify the divergence between the sparse actor distribution $Q$ and the dense policy distribution $P$ at each generated position, Sparrow uses the per-token acceptance rate (equivalent to L1 overlap):

$$\alpha = \mathbb{E}_{x \sim Q}\!\left[\min\!\left(\frac{p(x)}{q(x)}, 1\right)\right] = \mathbb{E}_{x \in V}\!\left[\min(p(x), q(x))\right]$$

Profiling Qwen3-1.7B Thinking up to 40K tokens reveals extreme right-skewness: even at a tiny KV budget of 512, most tokens achieve $\alpha > 0.999$. Consequently, average acceptance rate fails as a stability predictor—under a 37K cutoff, KV budgets of 4096 (stable) and 2560 (collapses) yield nearly indistinguishable averages of 0.977 and 0.968, and mean $\alpha$ correlates weakly with sequence length (Pearson $r \approx -0.1$). Excluding tokens above 0.999, the remaining tail fits a scaled Beta distribution on $[0, 0.999]$ with Kolmogorov–Smirnov statistics under 0.04, where aggressive budgets exhibit much heavier tails (variance 0.19 at budget 512 vs. 0.05 at budget 16384 in the 20K–22K bucket).

Replacing the mean with the lower 5th-percentile per-token acceptance rate isolates the small fraction of divergent tokens responsible for collapse. This tail metric correlates strongly with sequence length (Pearson $r = -0.55$) and exhibits training-iteration invariance: between RL iteration 1 and iteration 550 under dense training, the same sparsity configuration produces nearly identical 5th-percentile $\alpha$, enabling reliable offline calibration before long RL runs.

**2. Dynamic Sparsity Scheduling: Holding a Scale-Consistent Stability Threshold Across Long Trajectories**

Under any fixed KV budget, 5th-percentile acceptance rate decays steadily as generation length grows, leaving late tokens vulnerable to severe actor–policy mismatch. Sparrow partitions the 37K generation horizon into 19 position bins of 2K tokens each (20 bins up to 40K) and profiles 18 block-sparse configurations (varying page counts at page size 16) on a math calibration set composed of AIME 2024, 2025, and 2026 repeated 8×, approximating per-token $\alpha$ from Top-20 inference tokens and dense log-probabilities.

For a given target divergence level, dynamic sparsity scheduling searches horizontally across configurations in each length bin to pick the smallest KV budget that meets the target, progressively loosening sparsity as sequences grow. Controlled sweeps over targets 0.75, 0.80, 0.86, and 0.92 across Qwen3-1.7B, 4B, and 8B Thinking models show that targets below threshold (0.75, 0.80) collapse, whereas **0.86 (optimal band 0.86–0.90)** consistently preserves stable training across all three scales. Crucially, larger models require larger KV budgets at every sequence length to maintain the same 0.86 tail alignment (14B > 8B > 4B > 1.7B), which—alongside attention's shrinking share of total compute—explains why sparse-rollout speedups taper as model size grows.

**3. Cost Model & Page-Size Optimization: Selecting Pareto-Optimal Block Granularity via eFLOPs**

Multiple block-sparse layouts (page size vs. number of selected pages) can hit the same 0.86 threshold at different hardware costs. Following an equivalent-FLOPs (eFLOPs) framework parameterized by model size $P$, rollout count $N$, prompt/generation lengths $L_{\text{in}}, L_{\text{out}}$, KV dimension $D$, GQA ratio $r$, and inverse GPU memory bandwidth $I$, Sparrow models total decoding cost as $C = C_{\text{comp}} + I \cdot C_{\text{mem}}$ and decomposes block-sparse decoding into attention execution plus page-level landmark scoring:

$$C_{\text{sparse}} = \underbrace{2 N P L_{\text{out}} + 2(r + I) N D B L_{\text{out}}}_{C_{\text{sparse, no scoring}}} + \underbrace{(2 + 2I) N L_{\text{in}} D L_{\text{out}} + \frac{(r + I) N D L_{\text{out}}^2}{2 \cdot \text{pagesize}}}_{C_{\text{scoring}}}$$

Evaluating page sizes 16, 32, 64, and 128 under H200 (and B200) arithmetic intensity demonstrates that **page size 16 dominates the cost–alignment Pareto frontier** across generation lengths (with page size 32 only approaching parity near 30K tokens). Because landmark scoring and Top-$k$ selection incur minimal latency once page size reaches 16 under optimized kernels (Vortex), finer page granularity achieves the 0.86 tail target with a smaller total KV budget and lower end-to-end decoding cost.

**4. Online LoRA Distillation (DistillSparse): Breaking the Vanilla Sparsity Ceiling**

While dynamic scheduling optimizes within a fixed sparse inference operator, DistillSparse actively pulls the sparse actor distribution closer to the dense policy during RL training. Because sparse rollouts already generate trajectories and dense policy updates already recompute dense log-probabilities $\log \pi_\theta^{\text{dense}}$, on-policy distillation reuses both without extra rollout generation.

To avoid corrupting the dense policy weights $\theta$ with sparse adaptation gradients, DistillSparse attaches a dedicated LoRA module $\phi$ exclusively during sparse rollout ($\pi_{\theta,\phi}^{\text{sparse}}$) and drops it during dense log-probability recomputation and base-model updates ($\pi_\theta^{\text{dense}}$). At each iteration, the base weights $\theta$ are updated with the dense PPO objective, then frozen while $\phi$ is updated via sparse PPO plus KL distillation toward the dense policy, followed by refreshing inference weights. On Qwen3-1.7B Thinking, starting with the 0.86 schedule (2.2× speedup) and distilling for 20K examples raises tail alignment across all sparsity settings—boosting the previously unstable 0.80 schedule (2.5× speedup) up to the ~0.86 threshold so training can safely switch to 2.5× rollout speedup for the remainder of the run.

### Loss & Training
All 37K-context RL runs enable Truncated Importance Sampling (TIS) by default, as even dense-rollout dense-training crashes at 37K length due to numerical mismatch between inference decode kernels and training prefill kernels. The dense base parameters $\theta$ are updated with TIS-corrected PPO using dense FSDP log-probabilities; when DistillSparse is active, $\theta$ is frozen and the rollout-only LoRA parameters $\phi$ are optimized with:

$$\mathcal{L}_{\text{LoRA}}(\phi) = \mathcal{L}_{\text{PPO\_Sparse}}(\phi) + \lambda \, \mathcal{L}_{\text{KL}}\!\left(\pi_{\theta,\phi}^{\text{sparse}} \,\|\, \pi_{\theta}^{\text{dense}}\right)$$

Dynamic sparsity scheduling is implemented on top of the open-source Vortex sparse-attention library, while the DistillSparse overhead study runs on Verl with FSDP, SGLang, Vortex_torch, Flash Sparse Attention, and PEFT.

## Key Experimental Results

### Main Results
Math reasoning experiments train Qwen3 Thinking models (1.7B, 4B, 8B, 14B) for one epoch on Polaris (53K examples for 1.7B/4B/14B; 33K for 8B) with a 37K generation cutoff, evaluated on AIME 2024/2025/2026 (Mean@16 / Pass@16) and AMC22/23, AMC12 (Mean@4). Throughput and one-step RL speedups are profiled on 4×H200 GPUs using AIME24 repeated 8× with a 32K cutoff.

| Model & Setup | AIME25 (Mean@16) | AIME26 (Mean@16) | AIME24 (Mean@16) | AMC22/23 | AMC12 | Rollout Speedup | RL One-Step Speedup |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B Dense | 0.4322 | 0.4833 | 0.5687 | 0.8072 | 0.7333 | 1.00× | 1.00× |
| Qwen3-1.7B Sparse (0.92) | 0.4625 | 0.4875 | 0.5770 | 0.8340 | 0.7222 | — | — |
| Qwen3-1.7B Sparse (0.86) | 0.4145 | 0.4645 | 0.5416 | 0.8192 | 0.7166 | **2.21×** | **1.97×** |
| Qwen3-1.7B DistillSparse | 0.4354 | 0.4562 | 0.5333 | 0.7333 | 0.8072 | **2.50×** (Phase 2) | — |
| Qwen3-4B Dense | 0.7145 | 0.7229 | 0.7750 | 0.8000 | 0.9367 | 1.00× | 1.00× |
| Qwen3-4B Sparse (0.86) | 0.7416 | 0.7125 | 0.7560 | 0.7944 | 0.9397 | **2.41×** | **2.11×** |
| Qwen3-8B Dense | 0.7083 | 0.6979 | 0.7770 | 0.8111 | 0.9337 | 1.00× | 1.00× |
| Qwen3-8B Sparse (0.86) | 0.7145 | 0.6979 | 0.7791 | 0.8277 | 0.9216 | **2.06×** | **1.81×** |
| Qwen3-14B Dense | 0.7500 | 0.7770 | 0.8125 | 0.8055 | 0.9396 | 1.00× | 1.00× |
| Qwen3-14B Sparse (0.86) | 0.7500 | 0.7708 | 0.8028 | 0.8111 | 0.9367 | **1.48×** | **1.35×** |

### Ablation Study
The table below summarizes cross-domain generalization to coding RL (Qwen3-1.7B Thinking trained for one epoch on 21K filtered TACO examples with a 24K cutoff) and empirical decoding latency across block-sparse page sizes (single H200, Vortex, fixed 1024 KV budget):

| Config | Key Metric / Latency | Note |
|---|---|---|
| Coding RL — Dense Baseline | LiveCodeBench 0.3970 / HumanEval+ 0.6219 / MBPP+ 0.5846 | dense rollout baseline |
| Coding RL — Sparse (0.86) | LiveCodeBench 0.3933 / HumanEval+ 0.6280 / MBPP+ 0.6084 | zero-sweep transfer of math 0.86 threshold matches or beats dense |
| Page-Size Latency — `16-64` (page=16) | 16K: 4.59ms / 24K: 5.13ms / 32K: 5.41ms | Pareto-optimal; finer blocks yield higher tail alignment |
| Page-Size Latency — `32-32` (page=32) | 16K: 4.47ms / 24K: 4.96ms / 32K: 5.30ms | close latency; approaches Pareto frontier near 30K |
| Page-Size Latency — `64-16` (page=64) | 16K: 4.30ms / 24K: 4.87ms / 32K: 5.12ms | slightly faster but worse tail alignment at equal budget |
| Page-Size Latency — `128-8` (page=128) | 16K: 4.13ms / 24K: 4.84ms / 32K: 5.07ms | only ~6%–10% faster than page=16, confirming low scoring overhead |

### Key Findings
- **Zero-sweep transfer of the 0.86 threshold**: Directly applying the 0.86 target calibrated on 1.7B–8B to Qwen3-14B (where one dense epoch takes 32 H200s for 8 days, making sweeps infeasible) keeps training reward within 1% of dense rollout and transfers cleanly to coding RL without retuning.
- **Speedup tapers with model scale**: Rollout speedup drops from 2.41× (4B) and 2.06× (8B) to 1.48× (14B) for two compounding reasons—attention accounts for a smaller share of total compute in larger models, and larger models require larger KV budgets to maintain the same 0.86 tail acceptance rate.
- **Low system overhead for DistillSparse**: On Qwen3-4B-Instruct (16K context, 2×H200), dense rollouts consume ~90% of epoch time and sparse attention speeds up rollouts by ~1.9×; although LoRA distillation adds ~55% to the small (~10%) update step, end-to-end training still achieves a **1.72×** speedup.
- **Reward filtering and off-policy correction cannot substitute for tail alignment**: Control experiments in Appendices A and E confirm that top-8-of-16 reward filtering fails to prevent sparse-rollout collapse, and neither TIS nor rejection sampling (Jackpot) stabilizes training under an aggressive KV budget of 1024.

## Highlights & Insights
- **Diagnosing RL collapse via lower-tail alignment**: Modeling the non-trivial token mismatch tail with a scaled Beta distribution reveals why average acceptance rate is blind to collapse; shifting to the 5th-percentile metric uncovers a clean, scale-consistent stability boundary (~0.86).
- **Iteration-invariant offline calibration**: Because the 5th-percentile acceptance rate stays nearly constant from RL iteration 1 to iteration 550, a single pre-training calibration sweep suffices to set the dynamic schedule for an entire long-context RL run.
- **Contamination-free rollout adapters**: DistillSparse's pattern of attaching a LoRA adapter strictly during rollout and distilling it from already-computed dense log-probabilities cleanly decouples inference acceleration from policy optimization; the same recipe can transfer to quantized rollouts (FP8/INT4) or draft-model alignment in speculative RL.

## Limitations & Future Work
- **Narrow model-family and task scope**: Experiments focus exclusively on Qwen3 models and text-based verifiable-reward tasks (math and coding); whether the ~0.86 threshold holds across MoE architectures, MLA attention, multimodal RL, or alternative policy optimizers remains to be validated.
- **Page-size floor and coupled benchmarking**: Engine constraints restrict evaluation to page sizes $\ge 16$, and the DistillSparse system-overhead benchmark (Appendix D) uses a fixed sparse budget rather than the full dynamic schedule.
- **Closed-loop online scheduling**: Future work could replace the manual phase transition (switching from 0.86 to 0.80 after 20K examples) with an online controller that continuously tightens the KV budget as DistillSparse improves sparse–dense alignment.

## Related Work & Insights
- **vs FlashRL / AReaL / Jackpot (off-policy mismatch correction)**: Importance-sampling and rejection-sampling methods handle mild mismatch from staleness or quantization, but break down or discard excessive signal under sparse attention's extreme tail KL spikes; Sparrow controls mismatch at the rollout source and works alongside TIS.
- **vs Quest / ShadowKV / Native Sparse Attention (inference sparse attention)**: Prior sparse-attention work optimizes downstream inference accuracy or static compression, whereas high rollout accuracy does not guarantee RL stability; Sparrow links block-sparse configuration directly to per-token tail policy alignment and RL decoding cost.
- **vs SPEC-RL / RhymeRL / Async RL (rollout system acceleration)**: Speculative decoding struggles under large RL batch sizes and single-epoch training, while asynchronous RL leaves total decoding FLOPs unchanged; Sparrow cuts KV-cache traffic directly and is orthogonal to asynchronous orchestration.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Pinpointing the 5th-percentile tail acceptance rate as the scale-consistent stability criterion for sparse-rollout RL and pairing it with rollout-only LoRA distillation is sharp and well-motivated.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Spans Qwen3 1.7B–14B at 37K context across math and coding with H200 throughput profiling, though broader model-family coverage and end-to-end dynamic-schedule DistillSparse benchmarks would strengthen generality.
- Writing Quality: ⭐⭐⭐⭐☆ Clearly structured around two controlled studies, an explicit cost model, and practical empirical validation, with minor simplifications in appendix overhead profiling.
- Value: ⭐⭐⭐⭐⭐ Directly tackles the 70%–90% rollout bottleneck in long-CoT RLVR with concrete, reusable guidelines (0.86 tail threshold, page size 16, and DistillSparse).

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] SPELL: Self-Play Reinforcement Learning for Evolving Long-Context Language Models](../../ICLR2026/reinforcement_learning/spell_self-play_reinforcement_learning_for_evolving_long-context_language_models.md)
- [\[ICLR 2027\] Bilinear World Models: Learning Representations with Structured Dynamics for Efficient Control](bilinear_world_models_learning_representations_with_structured_dynamics_for_effi.md)
- [\[ICLR 2027\] Prior-Data Fitted Networks for In-Context Off-Policy Evaluation](prior-data_fitted_networks_for_in-context_off-policy_evaluation.md)
- [\[NeurIPS 2026\] ECHO-2: A Large-Scale Distributed Rollout Framework for Cost-Efficient Reinforcement Learning](../../NeurIPS2026/reinforcement_learning/echo_2_a_large_scale_distributed_rollout_framework_for_cost_efficient_reinforcem.md)
- [\[ICLR 2026\] Structured In-context Environment Scaling for Large Language Model Reasoning](../../ICLR2026/reinforcement_learning/structured_in-context_environment_scaling_for_large_language_model_reasoning.md)

</div>

<!-- RELATED:END -->

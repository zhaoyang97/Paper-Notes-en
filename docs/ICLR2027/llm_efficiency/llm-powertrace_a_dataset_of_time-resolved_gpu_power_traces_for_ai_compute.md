---
title: >-
  [Paper Note] LLM-PowerTrace: A Dataset of Time-Resolved GPU Power Traces for AI Compute
description: >-
  [ICLR 2027][LLM Efficiency][GPU Power Traces] LLM-PowerTrace releases 100-ms per-GPU power traces across 1,788 fine-tuning and 405 inference runs with full metadata, defining grid-facing metrics and power/energy scaling laws achieving 1.3%-6.1% held-out median error on unseen inference regimes.
tags:
  - ICLR 2027
  - LLM Efficiency
  - GPU Power Traces
  - Power Scaling Laws
  - Grid-Interactive AI
date: 2026-12-19
content_hash: 6ec80cd642f20fa0
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/llm-powertrace_a_dataset_of_time-resolved_gpu_power_traces_for_ai_compute/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/llm-powertrace_a_dataset_of_time-resolved_gpu_power_traces_for_ai_compute/) for clean math rendering, diagrams, and cross-venue search.

# LLM-PowerTrace: A Dataset of Time-Resolved GPU Power Traces for AI Compute

**Conference**: ICLR 2027  
**arXiv**: [2610.38315](https://arxiv.org/abs/2610.38315)  
**OpenReview**: [https://openreview.net/forum?id=kEzHZvnAee](https://openreview.net/forum?id=kEzHZvnAee)  
**Code**: [https://systems-power-review.github.io/training-power-trace-explorer/](https://systems-power-review.github.io/training-power-trace-explorer/)  
**Area**: LLM Efficiency  
**Keywords**: GPU power traces, LLM efficiency, power grid impact, scaling laws, fine-tuning and inference benchmark  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/llm-powertrace_a_dataset_of_time-resolved_gpu_power_traces_for_ai_compute/](https://en.papernotes.org/ICLR2027/llm_efficiency/llm-powertrace_a_dataset_of_time-resolved_gpu_power_traces_for_ai_compute/)  

## TL;DR
This paper introduces LLM-PowerTrace, an open dataset of 100-ms per-GPU power traces across 1,788 LLM fine-tuning runs and 405 inference serving runs paired with full configuration metadata, along with grid-facing dynamic metrics and power/energy scaling laws that predict unseen inference regimes within 1.3%–6.1% median error.

## Background & Motivation
AI data centers are among the fastest-growing electricity loads, yet their operational impact on power distribution and electric grids extends far beyond bulk energy consumption. Modern AI clusters synchronously transition thousands of accelerators across compute-bound, memory-bound, communication-bound, and idle phases, producing sharp peaks and fast ramps on sub-second to minute timescales—for instance, a single July 2024 transmission fault in Northern Virginia abruptly disconnected roughly 1,500 MW of data center load almost simultaneously. Existing LLM energy benchmarks such as Words to Watts, ML.ENERGY, and MLPerf Power report only aggregate scalars (e.g., joules per token or total run energy) without releasing raw time series. Conversely, serving datasets like BurstGPT log request arrivals without power telemetry, while cluster datasets like MIT Supercloud capture heterogeneous user jobs rather than controlled, configuration-labeled LLM sweeps.

This gap leaves researchers unable to connect workload knobs—model architecture, concurrency, quantization, parallelism, and arrival patterns—to instantaneous power waveforms, ramp rates, and cross-GPU synchronization. Bridging it has been difficult because it spans two distinct communities: running systematic single-factor sweeps across multiple GPU generations with aligned high-resolution telemetry and request logs, while translating those raw waveforms into metrics and extrapolatable analytical models actionable for data center operators and grid planners.

With mature open-weight LLM families (Gemma, Llama, Qwen, DeepSeek, Mistral/Mixtral) and standardized serving engines (vLLM, SGLang), building a reproducible, configuration-resolved power waveform benchmark is now practical. **Core idea: collect 100-ms per-GPU power traces and aligned execution metadata through controlled sweeps across fine-tuning and inference, define grid-facing dynamic metrics over a three-layer factor taxonomy (workload, execution, hardware), and fit FLOPs-based fine-tuning and saturating inference scaling laws to extrapolate power and energy behavior beyond measured configurations.**

## Method

### Overall Architecture
LLM-PowerTrace follows a three-stage workflow: controlled trace collection, grid-facing waveform characterization, and scaling-law plus analytical-model calibration. Controlled single-factor sweeps span fine-tuning (Transformers + Accelerate) and serving (vLLM, plus an SGLang calibration set for disaggregated serving) across NVIDIA L40S, A100, H100, and H200 GPUs at 100-ms resolution. From the aligned traces, the framework extracts five grid-facing metrics—energy, power quantiles, 99th-percentile ramps, spectral entropy, and cross-GPU synchronization—to quantify how workload, execution, and hardware shape the waveform. Finally, the traces support fitting a FLOPs-based fine-tuning energy scaling law, a saturating instantaneous inference power scaling law, and a shared calibration for prefill–decode disaggregated serving models.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Controlled Configs<br/>Workload + Execution + GPU"] --> B["Multi-Platform High-Res Trace Collection<br/>1,788 Fine-Tuning + 405 Inference (100 ms)"]
    B --> C["Grid-Facing Dynamic Metrics<br/>Energy / Quantiles / Ramps / Entropy / Sync"]
    C --> D["Fine-Tuning FLOPs Energy Scaling Law<br/>Compute + Step-Overhead Amortization"]
    C --> E["Saturating Inference Power Scaling Law<br/>Concurrency/Size/Length/Clock/Precision"]
    C --> F["Disaggregated Serving Calibration<br/>Prefill-Decode Capacity & Power"]
    D --> G["Unseen Config & Real-Traffic Prediction"]
    E --> G
    F --> G
```

### Key Designs

**1. Multi-Platform High-Res Trace Collection: linking controlled configs and events to 100-ms per-GPU power**

To overcome the lack of controlled, time-resolved public data, the dataset splits into fine-tuning and inference subsets with single-factor sweeps. The fine-tuning subset contains 1,788 runs on L40S, A100, H100, and H200 nodes (four homogeneous GPUs per main run) using the Alpaca dataset (up to 52K samples). It spans dense and MoE models from Gemma 1–4, Llama 2/3.x, Qwen2/3, DeepSeek, and Mistral/Mixtral, sweeping fine-tuning method (Full, LoRA, QLoRA), micro-batch size (1–32), sequence length (128–2048), gradient accumulation and checkpoint intervals (1–16), precision (BF16, FP16, 4-bit NF4), and parallelism (DP and layer-wise MP). A lightweight `nvidia-smi` logger polls per-GPU instantaneous power, SM clock, and utilization every 100 ms.

The inference subset contains 405 complete vLLM serving runs on A100, H100, and H200 GPUs serving dense Qwen3 (0.6B–32B), MoE Qwen3-30B-A3B, and Llama-3.1 (8B, 70B) at tensor-parallel (TP) degrees 1, 2, and 4. Controlled sweeps vary maximum concurrency (1–256), locked SM clock (345–1980 MHz), weight and KV-cache quantization (BF16, FP8, GPTQ-INT4), input/output length pairs, and arrival processes (closed-loop, Poisson, and replayed BurstGPT traffic). DCGM polls all node GPUs synchronously every 100 ms for power (field 155), hardware cumulative energy (field 156), clocks, and activity counters, aligned with per-request timelines. An online explorer and automated validation pipeline further support reviewed community trace submissions.

**2. Grid-Facing Dynamic Metrics: capturing peaks, ramps, regularity, and cross-GPU synchronization**

Bulk energy and joules per token hide the fast electrical transients that stress data center feeders, transformers, and grid frequency regulation. Given per-GPU traces $P_i(t)$ and aggregate node power $P_\Sigma(t)=\sum_{i=1}^G P_i(t)$, the paper defines five metric families: energy (total $E$ and energy per token $e_{\mathrm{tok}}$), power level (mean $\bar{P}$ and outlier-resistant 5th/95th quantiles), ramp rate (99th percentile of absolute lag-$\Delta$ power change $|R_\Delta(t)|=|P(t)-P(t-\Delta)|/\Delta$), temporal regularity, and cross-GPU synchronization.

Regularity is quantified via normalized spectral entropy $H_{\mathrm{spec}} = -\sum_{k=1}^K p_k \log p_k / \log K$ over the nonzero-frequency FFT power spectrum of the mean-centered trace; lower entropy indicates concentrated periodic cycles (such as gradient accumulation or checkpoint drops), while higher values indicate irregular fluctuations. Synchronization measures whether per-device ramps add constructively at the node level:

$$\Gamma_{\Delta} = \frac{R_{\Delta}^{(0.99)}\!\left(\sum_{i=1}^{G} P_i\right)}{\sum_{i=1}^{G} R_{\Delta}^{(0.99)}(P_i)}$$

Values near 1 mean GPUs ramp in lockstep so their transients sum fully. Across 19 closed-loop tensor-parallel inference runs, the 1-s synchronization factor has a median of 0.93 (range 0.76–1.01), confirming that TP amplifies node-level electrical ramps almost linearly with GPU count.

**3. Fine-Tuning FLOPs Energy Scaling Law: separating per-token compute from amortized step overhead**

To extrapolate fine-tuning energy across unseen model sizes, batch sizes, and sequence lengths, the authors analytically compute per-optimizer-step GEMM FLOPs accounting for GQA, gated MLPs, sliding-window attention, active MoE experts, and fine-tuning method (full backward costs $2\times$ forward GEMMs, whereas LoRA/QLoRA freeze base weights and omit base weight-gradient GEMMs), yielding $F_{\mathrm{step}} \propto A B_\mu (N_{\mathrm{act}} S + \kappa_{\mathrm{att}} L d_{\mathrm{model}} S^2)$. Under a fixed hardware and execution setup, measured step energy is tightly affine in analytical FLOPs ($R^2=0.992$ on H200 QLoRA). Normalizing by step tokens $A B_\mu S$ yields the energy-per-token scaling law:

$$e_{\mathrm{tok}} = \frac{E_{\mathrm{step}}}{A B_{\mu} S} \sim c_1 N_{\mathrm{act}} + c_2 S + \frac{c_3}{A B_{\mu} S}$$

This cleanly decomposes per-token energy into linear-layer compute scaling with active parameters, quadratic attention cost amortized per token, and fixed step-level overhead amortized by larger effective batches. Combined with $E_{\mathrm{step}}=\bar{P}_{\mathrm{step}} T_{\mathrm{step}}$, once mean power approaches the hardware sustained envelope $P_{\mathrm{sat},H}$, additional workload manifests primarily as longer step duration rather than higher power.

**4. Saturating Inference Power Scaling Law: predicting instantaneous waveforms from active requests**

Unlike iterative fine-tuning, serving power fluctuates continuously with the number of running requests $n(t)$ and saturates nonlinearly near the GPU power limit—plain power laws break down badly as load approaches TDP (held-out RMS 0.239). Using an 8-step pre-specified model selection and joint fitting procedure, the authors derive a saturating logistic law for instantaneous node power:

$$P(t) = G P_{0,H} + \mathbf{1}[n(t)>0]\, G S_H \phi(f) m_{\mathrm{KV}} \sigma\!\big(z(t)\big)$$

Here $P_{0,H}$ is the measured loaded-idle power per GPU, $S_H$ is the platform power scale, $\phi(f)=e^{\beta \ell_f + \beta_2 \ell_f^2}$ scales the envelope under locked SM clocks, $m_{\mathrm{KV}}=0.967$ scales it for FP8 KV caches, and the load index $z(t)=\theta_H + \delta \ell_N + \gamma_1 \ell_n(t) + \gamma_2 \ell_n(t)^2 + b_{\mathrm{len}} \ell_L + b_w$ combines log active parameters per GPU ($\ell_N=\log(N_{\mathrm{act}}/(8G))$), running requests ($\ell_n=\log(n(t)/32)$), mean decode context ($\ell_L=\log((\mathrm{ISL}+\mathrm{OSL}/2)/512)$), and Hopper weight-quantization shifts $b_w$ ($-0.814$ for FP8, $-0.918$ for INT4; omitted on A100 where dequantization kernels raise power). Because the law outputs an instantaneous trajectory $P(t)$, arrival dynamics enter purely through $n(t)$, enabling prediction of mean power, 95th-percentile peaks, and 1-s waveforms.

**5. Disaggregated Serving Calibration: validating analytical capacity and power models**

To demonstrate utility beyond empirical scaling laws, the authors collect a separate SGLang calibration set on H200 GPUs for prefill–decode disaggregated serving under fixed-length, Mooncake, and Azure conversation distributions. Using 905 prefill and 781 decode per-GPU observations, they fit one shared set of compute/bandwidth utilization coefficients and capped linear power ramps per role, then evaluate serving capacity and total GPU power across 24 $x\mathrm{p}\,y\mathrm{d}$ instance allocations per workload without deployment-specific retuning.

## Key Experimental Results

### Main Results

The table below summarizes quantitative validation across the three modeling benchmarks: fine-tuning scaling law calibration (H200 QLoRA), the frozen inference scaling law on fitted and strictly held-out regimes, and disaggregated serving calibration across 24 deployments per workload.

| Task / Evaluation Set | Runs $n$ | Metric | Result | Note |
|---|---|---|---|---|
| Fine-tuning: $E_{\mathrm{step}}$ vs. $F_{\mathrm{step}}$ (H200 QLoRA) | — | $R^2$ | 0.992 | Checkpoints removed; tightly affine |
| Fine-tuning: $e_{\mathrm{tok}}$ vs. batch / seq. len / size | — | $R^2$ | 0.997 / 1.000 / 0.940 | Leave-one-level-out predictions largely within $\pm 5\%$ |
| Inference law: fitted runs (mean power) | 253 | Median $\lvert\text{err}\rvert$ / $\le 5\%$ share | 2.7% / 68% | Bias +0.1% |
| Inference law: free-length generation (held-out) | 9 | Median $\lvert\text{err}\rvert$ / $\le 5\%$ share | 4.6% / 78% | Bias -3.5% |
| Inference law: Poisson 2-min segments (held-out) | 120 | Median $\lvert\text{err}\rvert$ / $\le 5\%$ share | 2.3% / 100% | $n(t)$ rebuilt from per-request logs |
| Inference law: BurstGPT H200 mean power (held-out) | 25 | Median $\lvert\text{err}\rvert$ / $\le 5\%$ share | 2.3% / 68% | Median 1-s trace correlation 0.83 |
| Inference law: BurstGPT Llama-3.1-70B (held-out) | 10 | Median $\lvert\text{err}\rvert$ / $\le 5\%$ share | 2.4% / 100% | Generalizes to unseen model family |
| Inference law: BurstGPT H100 locked clock (held-out) | 23 | Median $\lvert\text{err}\rvert$ / $\le 5\%$ share | 6.1% / 39% | Highest held-out error on locked-clock host |
| Disaggregated serving: Fixed / Mooncake / Azure | 24 each | Capacity / Power MAPE | 1.25%/2.28%, 3.15%/2.35%, 1.68%/2.23% | SGLang on H200; single shared calibration |

### Ablation Study

During stepwise construction of the inference scaling law, candidate functional forms were selected by held-out RMS error in $\log(\bar{P}-G P_{0,H})$ (primary score averages all applicable held-out tests; lower is better):

| Selection Step & Candidate Form | Params $k$ | Primary Held-Out RMS | Note |
|---|---|---|---|
| Step 1: Power law (linear load) | 5 | 0.239 | Fails as models approach GPU power limit |
| Step 1: Saturating logistic (linear load) | 8 | 0.196 | Adding saturation substantially cuts error |
| Step 1: Saturating + quadratic load (selected) | 9 | **0.110** | Leave-one-model 0.107; 1–64 $\to$ 128–256 load 0.114 |
| Step 2: TP sharing $\alpha=-\delta$ (selected) | 3 | **0.170** | Acts like $1/G$ model per GPU; beats free $\alpha$ (0.178) |
| Step 3: Clock inside $z$ (linear / quadratic) | 2 / 3 | 0.332 / 0.222 | Shifts load index without scaling ceiling |
| Step 3: Clock on $S_H$ (quadratic, selected) | 3 | **0.057** | Clock directly scales power envelope |
| Step 4: No length term vs. decode context (selected) | 3 vs 4 | 0.086 $\to$ **0.0577** | $\mathrm{ISL}+\mathrm{OSL}/2$ edges out total length (0.0583) |
| Step 5: H200 FP8 / INT4 weights in $z$ (selected) | — | 0.197$\to$**0.032** / 0.232$\to$**0.025** | Significant ($p=0.012 / 0.015$); A100 non-significant |

### Key Findings
- **Arrival process dominates inference power ramps**: On the exact same deployment (Qwen3-32B, $2\times$H200), switching from a steady to a bursty BurstGPT segment widens the 5th–95th percentile power band from ~20 W to 1,100 W and jumps the 99th-percentile 1-s ramp ~20$\times$ (35 to 738 W/s). Under Poisson arrivals, rates $\le 1$ req/s produce ramps above 330 W/s as GPUs drain to idle between requests, whereas $\ge 2$–4 req/s keeps GPUs busy and cuts ramps ~10$\times$ to 29–73 W/s.
- **Power saturation makes ramps non-monotonic**: In 12 of 18 concurrency series, ramp rates peak at intermediate load (8–64 requests) and drop once GPUs saturate near TDP; similarly, 2,048-token prompts pin power near 700 W and exhibit the smallest ramps (20 W/s vs. 39–56 W/s for shorter prompts).
- **Energy efficiency and grid friendliness can conflict**: On H100, energy per token is minimized near 1,200 MHz (0.13 J/tok), whereas the 99th-percentile ramp rises monotonically with SM clock (8 to 68 W/s). Likewise, MoE Qwen3-30B-A3B uses less energy per token than dense Qwen3-32B (0.29 vs. 0.52 J/tok) but ramps 1.6$\times$ faster (76 vs. 48 W/s) with higher spectral entropy (0.74 vs. 0.58); in fine-tuning, QLoRA saves memory yet runs slower and consumes more energy than Full and LoRA due to dequantization overhead.
- **Batching and weight quantization drive energy savings, while KV quantization barely shifts power**: Raising concurrency from 1 to 256 cuts energy per output token by 17–72$\times$; FP8 and GPTQ-INT4 weights reduce it by a median 30% and 39%, whereas an FP8 KV cache saves only a median 2.7% (at most 5%).

## Highlights & Insights
- **Reframing LLM efficiency through a power-systems lens**: Rather than stopping at joules per token, the paper defines 99th-percentile ramp rates, spectral entropy, and cross-GPU synchronization $\Gamma_\Delta$, exposing operationally critical phenomena such as near-complete constructive ramp addition under tensor parallelism (median 0.93) and 20$\times$ ramp surges under bursty traffic.
- **Physically grounded, compact inference scaling law**: Modeling all workload factors along one logistic saturation curve—and distinguishing terms that shift effective load ($z$, like Hopper weight quantization) from terms that scale the power ceiling ($S_H$, like locked SM clocks and FP8 KV cache)—achieves 2.3% median mean-power error and 0.83 1-s trace correlation on held-out BurstGPT replays with just 13 shared continuous parameters.
- **Reusable infrastructure for community extension**: Releasing aligned 100-ms telemetry, request timelines, full run metadata, an interactive explorer, and an automated validation pipeline establishes a clean template that can be extended to multi-node pretraining, speculative decoding, and grid-interactive cluster scheduling.

## Limitations & Future Work
- **Sensor smoothing and sub-100 ms blind spots**: Fine-tuning uses `nvidia-smi` and the main inference subset uses DCGM field 155 (a smoothed average), while A100/H100 on-board sensors average over part of the runtime, attenuating sub-second spikes; future releases plan to log instantaneous DCGM field 157.
- **Known weaknesses in the inference scaling law**: Tensor parallelism is the weakest term (overpredicted by 4.8%–8.7%), closed-loop Llama-3.1-70B is overpredicted by 10.4%, and fitting $S_H$ freely places the H200 ceiling at 725 W (slightly above the 700 W limit). Moreover, the law cannot capture batch-turnover ramps on always-full servers and its coefficients are specific to vLLM and the tested GPUs.
- **Scope beyond single-node GPUs**: Fine-tuning is currently limited to single-node 4-GPU runs without multi-node collective communication swings, server/facility-level overhead (CPU, memory, cooling, PSU losses), or modern serving policies such as speculative decoding and chunked-prefill tuning—all natural targets for future dataset extensions.

## Related Work & Insights
- **vs ML.ENERGY (Chung et al., 2025) / Words to Watts (Samsi et al., 2023)**: Prior LLM energy benchmarks report aggregate joules per token across inference knobs without releasing raw time series; LLM-PowerTrace releases 100-ms per-GPU waveforms for both fine-tuning and inference, unlocking ramp, peak, and synchronization analysis.
- **vs BurstGPT (Wang et al., 2025)**: BurstGPT captures real-world LLM arrival and length distributions without hardware power measurements; this paper replays steady and bursty BurstGPT segments to directly link realistic arrival processes to GPU power trajectories.
- **vs MIT Supercloud (Samsi et al., 2021)**: MIT Supercloud also provides 100-ms per-GPU telemetry, but over uncontrolled, heterogeneous cluster jobs; LLM-PowerTrace's controlled single-factor sweeps with full configuration labels enable causal attribution and quantitative scaling laws.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic, configuration-labeled 100-ms GPU power trace dataset covering both LLM fine-tuning and inference, paired with grid-facing metrics and dual scaling laws.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ 2,193 controlled runs across four GPU generations, five major LLM families, and comprehensive sweeps, with rigorous held-out validation, disaggregated-serving calibration, and transparent caveats.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-organized three-layer taxonomy, clear physical intuition, and thorough appendices documenting derivations, quality flags, and excluded hosts.
- Value: ⭐⭐⭐⭐⭐ Provides a much-needed open data foundation bridging AI systems efficiency, data center power provisioning, and power-grid load modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] LT2: Linear-Time Looped Transformers](lt2_linear-time_looped_transformers.md)
- [\[ICLR 2027\] Learning to Predict Distributions over Weight Updates for Test-Time Adaptation](learning_to_predict_distributions_over_weight_updates_for_test-time_adaptation.md)
- [\[NeurIPS 2025\] On the Expressive Power of Mixture-of-Experts for Structured Complex Tasks](../../NeurIPS2025/llm_efficiency/on_the_expressive_power_of_mixture-of-experts_for_structured_complex_tasks.md)
- [\[ACL 2025\] LongReward: Improving Long-context Large Language Models with AI Feedback](../../ACL2025/llm_efficiency/longreward_improving_long-context_large_language_models_with_ai_feedback.md)
- [\[ICML 2026\] FOCUS: DLLMs Know How to Tame Their Compute Bound](../../ICML2026/llm_efficiency/focus_dllms_know_how_to_tame_their_compute_bound.md)

</div>

<!-- RELATED:END -->

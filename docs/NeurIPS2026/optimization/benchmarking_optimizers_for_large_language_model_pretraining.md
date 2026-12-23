---
title: >-
  [Paper Note] Benchmarking Optimizers for Large Language Model Pretraining
description: >-
  [NeurIPS 2026][Optimization][LLM pretraining] Through a standardized, controlled evaluation of 11 recent optimizers across four dense model scales, MoE architectures, varying batch sizes, and training durations (spending ~30,000 GPU hours across 2,900 trained models), this work establishes empirical Pareto frontiers and actionable hyperparameter guidelines for language model pretraining.
tags:
  - "NeurIPS 2026"
  - "Optimization"
  - "LLM pretraining"
  - "optimizer benchmark"
  - "AdEMAMix"
  - "D-Muon"
  - "hyperparameter tuning"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/benchmarking_optimizers_for_large_language_model_pretraining/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/benchmarking_optimizers_for_large_language_model_pretraining/) for clean math rendering, diagrams, and cross-venue search.

# Benchmarking Optimizers for Large Language Model Pretraining

**Conference**: NeurIPS 2026  
**arXiv**: [2509.01440](https://arxiv.org/abs/2509.01440)  
**Code**: [https://github.com/epfml/llm-optimizer-benchmark](https://github.com/epfml/llm-optimizer-benchmark)  
**Area**: Optimization  
**Keywords**: LLM pretraining, optimizer benchmark, AdEMAMix, D-Muon, hyperparameter tuning  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/benchmarking_optimizers_for_large_language_model_pretraining/](https://en.papernotes.org/NeurIPS2026/optimization/benchmarking_optimizers_for_large_language_model_pretraining/)  

## TL;DR
Through a standardized, controlled evaluation of 11 recent optimizers across four dense model scales, MoE architectures, varying batch sizes, and training durations (spending ~30,000 GPU hours across 2,900 trained models), this work establishes empirical Pareto frontiers and actionable hyperparameter guidelines for language model pretraining.

## Background & Motivation
The success of large language model pretraining rests upon data quality, model architectures, and scalable optimization algorithms. Over the past five years, while autoregressive transformer models have grown exponentially in size and downstream performance, the choice of optimizer has remained strikingly conservative: Adam and its decoupled weight decay variant AdamW have dominated deep learning and LLM pretraining for nearly a decade. In recent years, numerous alternative optimizers have emerged, promising faster convergence, lower memory footprint, communication efficiency, or better final loss. These include adaptive first-moment variants (AdEMAMix, ADOPT), sign-based updates (Lion, Signum), approximate second-order and orthogonal projection methods (Muon / D-Muon, SOAP, Sophia), schedule-free algorithms (SF-AdamW, Prodigy), and variance-reduced frameworks (MARS).

However, the existing evaluation landscape for these modern optimizers is fractured by inconsistent benchmarking protocols and narrow horizons. Many methods are validated only on short speedrun tasks (such as nanoGPT training competitions), mistaking aggressive early descent for sustained compute-optimal or over-training performance. Furthermore, critical implementation flaws pervade the literature—such as using coupled $\ell_2$ regularization inside momentum buffers (which breaks sign-based methods like Signum), omitting weight decay for 2D matrix parameters in early Muon formulations, truncating learning rate decay at 10% rather than 1%, or injecting unhelpful auxiliary objectives (such as z-loss) that invert optimizer rankings. Most critically, claims of superiority over AdamW often rely on undertuned AdamW baselines versus heavily tuned novel algorithms.

Consequently, practitioners lack dependable empirical guidance on whether switching optimizers yields tangible benefits at production scale, while researchers struggle to pinpoint promising theoretical avenues. **The core idea is to build a unified, large-scale, compute-controlled benchmarking suite for LLM pretraining on FineWeb and modern Llama architectures (from 124M to 720M dense and 520M MoE models), systematically isolating the effects of batch size, training horizon (from sub-Chinchilla to extended over-training), weight decay mechanisms, and learning rate scheduling.**

## Method

### Overall Architecture
The benchmarking pipeline standardizes the pretraining setup across multiple model scales and training regimes. The underlying network architecture uses a modern decoder-only Llama-like transformer featuring tied token embeddings, SwiGLU activation functions, RMSNorm normalization, and Rotary Position Embeddings (RoPE). Evaluated models span dense configurations (124M, 210M, 583M, and 720M parameters) as well as a 520M parameter sparse Mixture-of-Experts (MoE) model (8 experts with Top-2 routing). All models are pretrained on a clean, deduplicated 100B-token subset of FineWeb tokenized with the GPT-2 tokenizer under a fixed context length of 512 tokens.

Across the algorithm suite, 11 optimizers representing five methodological families are formalized within a unified mathematical framework. The benchmark applies a principled two-tier tuning methodology: extensive hyperparameter grid search is executed around near-Chinchilla optimal token horizons, and the resulting optimal configurations are subsequently transferred and validated across extended horizons and scaled batch regimes.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: FineWeb corpus & Llama architectures<br/>(124M-720M Dense / 520M MoE)"] --> B["1. Unified Optimizer Families & Parameter Group Partitioning<br/>(1D/scalar AdamW + 2D matrix specialized updates)"]
    B --> C["2. Correct Decoupled Weight Decay Implementation<br/>(Repairing sign-based & Muon matrix decay oversights)"]
    C --> D["3. Learning Rate Annealing & Scheduler Co-design<br/>(Cosine annealing to 0.01×γ_max + tuned warmup)"]
    D --> E["4. Multi-Scale & Multi-Horizon Controlled Evaluation<br/>(Small/Large Batch × Short/Chinchilla/Extended tokens)"]
    E --> F["Output: Validation loss, wall-clock Pareto frontiers & selection guide"]
```

### Key Designs

**1. Unified Optimizer Families and Tensor Dimension Partitioning: Standardizing updates across matrix and vector parameters**

Parameters across transformer layers exhibit distinct numerical properties and curvature sensitivities. The benchmark categorizes methods into five structured classes and formalizes their parameter group routing:
- **Adaptive first-moment extensions (AdamW, ADOPT, AdEMAMix)**: ADOPT decouples the momentum update from the current gradient by normalizing with the prior second-moment estimate $\boldsymbol{v}_{t-1}$ and applying an adaptive clamp $\mathtt{clamp}(\boldsymbol{g}_t / \max\{\sqrt{\boldsymbol{v}_{t-1}}, \varepsilon\}, t^{1/4})$; AdEMAMix introduces a dual-EMA scheme where a slow momentum buffer $\boldsymbol{m}_t^{\mathrm{slow}}$ governed by $\beta_3 \in [0.999, 0.9999]$ is blended with fast momentum $\boldsymbol{m}_t$ via a scheduled multiplier $\alpha(t)$.
- **Sign-based optimizers (Lion, Signum)**: Lion updates parameters via $\mathtt{sign}(\beta_1 \boldsymbol{m}_{t-1} + (1-\beta_1)\boldsymbol{g}_t)$ while tracking gradient EMA; Signum takes the sign of accumulated momentum.
- **Approximate second-order and orthogonal projection methods (Muon / D-Muon, SOAP, Sophia)**: Muon computes an approximate matrix sign / orthogonal polar factor of the Nesterov momentum buffer using 5 Newton-Schulz iterations on 2D weight matrices; SOAP rotates gradients into the eigenbasis of gradient covariance matrices, updates coordinate-wise second moments in that slowly evolving frame, and updates the basis every $\phi$ steps via QR decomposition; Sophia tracks diagonal curvature via Gauss-Newton-Bartlett estimators sampled from model softmax logits.
- **Schedule-free algorithms (SF-AdamW, Prodigy)**: SF-AdamW replaces learning rate schedules with Polyak-Ruppert and primal iterate averaging; Prodigy estimates the distance to the optimum $d_t$ through auxiliary EMA sequences, scaling steps adaptively.
- **Variance-reduced optimization (MARS)**: Employs a variance-reduction correction $\boldsymbol{c}_t = \boldsymbol{g}_t + \eta \frac{\beta_1}{1-\beta_1}(\boldsymbol{g}_t - \boldsymbol{g}_{t-1})$ in place of the raw gradient.

For structural optimizers (SOAP, Muon, MARS), the benchmark enforces tensor dimension partitioning: 1D bias vectors, RMSNorm gains, embedding tables, and the final classification head $\mathtt{lm\_head}$ are optimized using AdamW, while 2D attention and MLP projection matrices are processed by the specialized tensor kernels.

**2. Rectified Decoupled Weight Decay: Eliminating hidden failures in sign-based and matrix projection methods**

Weight decay plays an indispensable role in preventing unconstrained growth of parameter norms during transformer training. The authors uncover and resolve critical pitfalls in standard implementations:
First, standard PyTorch SGD momentum implementations introduce coupled $\ell_2$ regularization into the gradient buffer prior to computing sign updates:
$$\boldsymbol{x}_{t+1} \leftarrow \boldsymbol{x}_t - \gamma_t \mathtt{sign}\left(\beta \boldsymbol{m}_{t-1} + (1-\beta)\boldsymbol{g}_t - \lambda(1-\beta)\boldsymbol{g}_t\right)$$
When weight decay $\lambda$ is non-trivial, this directly corrupts the sign of the update direction. The benchmark introduces an explicit decoupled Signum implementation with Nesterov momentum:
$$\boldsymbol{x}_{t+1} \leftarrow \boldsymbol{x}_t - \gamma_t \left(\mathtt{sign}(\beta \boldsymbol{m}_t + \boldsymbol{g}_t) + \lambda \boldsymbol{x}_t\right)$$
Second, the original open-source Muon implementation completely omitted weight decay on its primary 2D matrix parameters. By benchmarking D-Muon—which applies decoupled weight decay uniformly across all parameter groups and scales update RMS to the $0.2 \sim 0.4$ range—the benchmark demonstrates that proper regularization resolves the severe performance collapse of basic Muon over extended horizons.

**3. Deep Learning Rate Annealing and Scheduler Co-design: Overcoming the 10% terminal rate stagnation**

Pretraining literature conventionally anneals the learning rate to 10% of its peak value ($\gamma_{\mathrm{end}} = 0.1 \times \gamma_{\max}$). The paper's systematic sweep reveals that 10% decay leaves substantial performance on the table, as the optimizer remains unable to settle into narrow loss valleys. Decaying $\gamma$ down to $0.01 \times \gamma_{\max}$ yields consistent validation gains across all model scales and schedulers without requiring extra training tokens. In addition, the interaction between optimizers, warmup, and schedulers is systematically mapped: while AdamW, AdEMAMix, and SOAP thrive under modest linear warmups (2,000 steps), sign-based optimizers (Signum, Lion), Sophia, and SF-AdamW require extended warmups (up to 25% of total training steps) to suppress early gradient variance. Furthermore, cosine decay consistently outperforms WSD and linear schedules across nearly all methods (with only Muon displaying a minor preference for WSD).

### Loss & Training
All models are trained on autoregressive cross-entropy token prediction. Experiments confirm that the auxiliary z-loss regularizer popular in OLMo codebases ($\mathcal{L}_z = 10^{-4} \log^2 \sum \exp(z_i)$) yields no stability or loss improvements, and when paired with small weight decay, distorts optimizer rankings; it is therefore excluded. Pretraining utilizes bfloat16 mixed-precision (with RMSNorm and softmax maintained in float32) and float32 optimizer states, distributed across A100-80GB, H100-80GB, and GH200-120GB GPU clusters using PyTorch DDP.

## Key Experimental Results

### Main Results
On the 720M parameter model trained with a 1M-token batch size (1,984 sequences of length 512), the final validation losses across training durations (8B tokens, Chinchilla-optimal ~14.4B tokens, and 48B tokens extended over-training) are summarized below (extracted from Figure 1 and Figure 17):

| Family | Optimizer | 8B Tokens (Short) | 16B Tokens (Chinchilla ~14.4B) | 48B Tokens (Extended) | Relative Behavior vs. AdamW |
|---|---|---|---|---|---|
| Baseline | **AdamW** | 3.238 | 3.125 | 2.998 | Standard baseline anchor |
| Dual-Momentum | **AdEMAMix** | **3.208** | **3.088** | **2.965** | Dominant across all horizons |
| Variance-Reduced | **MARS** | 3.212 | 3.092 | 2.968 | Matches AdEMAMix in large-batch setups |
| Orthogonal Projection | **D-Muon** | 3.220 | 3.102 | 2.981 | Robustly beats AdamW and base Muon |
| Eigenbasis Preconditioned | **SOAP** | 3.225 | 3.112 | 3.004 | Strong early on; overtaken by AdamW in long runs |
| Parameter-Free | **Prodigy** | 3.242 | 3.129 | 3.010 | Scales gracefully, tracking AdamW closely |
| Normalization-Order | **ADOPT** | 3.235 | 3.122 | 2.995 | Slightly outperforms or matches AdamW |
| Sign-Based | **Lion** | 3.285 | 3.180 | 3.065 | Degrades as model size scales to 720M |
| Sign-Based | **Signum** | 3.290 | 3.195 | 3.080 | Suffers scaling bottleneck on 720M model |
| Schedule-Free | **SF-AdamW** | 3.265 | 3.162 | 3.050 | Lags behind standard schedules at scale |
| Curvature-Clamped | **Sophia** | 3.230 | 3.160 | 3.095 | Strong early descent, severe degradation/instability later |

### Ablation Study

**1. Weight decay impact across short and extended training (124M model, Figures 7 & 23)**

| Optimizer | Weight Decay $\lambda$ | 2.1B Tokens (Short) Val Loss | 16.8B Tokens (Long) Val Loss | Empirical Findings & Dynamics |
|---|---|---|---|---|
| **AdamW** | $\lambda = 0$ (None) | 3.652 | 3.295 | Severe under-regularization; exploding parameter norms |
| **AdamW** | $\lambda = 0.1$ (Standard) | 3.630 | **3.245** | Optimal for long horizons |
| **AdamW** | $\lambda = 0.5$ (Large) | **3.595** | 3.268 | Accelerates short runs substantially |
| **Lion** | $\lambda = 0.1$ (Standard) | 3.710 | 3.310 | Requires aggressive regularization for sign steps |
| **Lion** | $\lambda = 0.5$ (Large) | **3.612** | 3.325 | Large decay allows Lion to beat standard AdamW in short runs |
| **Signum** | $\lambda = 0.1$ (Standard) | 3.725 | 3.330 | Requires decoupled formulation to preserve sign fidelity |
| **Signum** | $\lambda = 0.5$ (Large) | **3.620** | 3.340 | Dramatically narrows gap to adaptive methods |
| **Muon** | $\lambda_{\mathrm{1D}} = 0.1$ (Original) | 3.625 | 3.280 | Omits 2D weight decay; degrades severely over time |
| **D-Muon** | $\lambda = 0.1$ (Full) | 3.590 | **3.220** | Uniform decay restores robust regularization |

**2. Learning rate annealing depth ablation (210M model, Cosine schedule, Figure 15)**

| Terminal LR Ratio $\gamma_{\mathrm{end}} / \gamma_{\max}$ | Final Validation Loss | Perplexity (PPL) | Practical Implication |
|---|---|---|---|
| $0.1$ (Standard literature default 10%) | 3.185 | 24.17 | Premature step freeze prevents finding sharper minima |
| $0.01$ (Recommended guideline 1%) | **3.142** | **23.15** | Superior across all architectures and model scales |
| $0.001$ (0.1%) | 3.146 | 23.24 | Remains substantially superior to 10%, slightly behind 1% |
| $10^{-6}$ (Decaying to near-zero) | 3.155 | 23.45 | Can cause optimization stagnation in late training |

### Key Findings
- **AdEMAMix and MARS dominate large-scale regimes**: AdEMAMix delivers consistently superior validation loss across all model sizes (124M to 720M), batch sizes, and training durations. MARS scales exceptionally well with larger batch sizes (1M and 2M tokens), matching AdEMAMix as a top-tier performer.
- **SOAP's diminishing returns and computational penalty**: While SOAP excels in short-duration speedruns, AdamW narrows the margin and overtakes SOAP on extended training horizons. Furthermore, wall-clock measurements show SOAP's per-step time scales poorly as matrix dimensions increase due to recurring QR and eigenbasis computations.
- **Instability of Sophia over long horizons**: Sophia demonstrates catastrophic divergence when trained on small batch sizes or pushed beyond 130k steps in large-batch setups, experiencing gradient norm explosion.
- **Sign-based methods depend heavily on batch size**: Lion and Signum struggle under small batch sizes (16k tokens) due to stochastic gradient noise, improve dramatically at 262k-token batch sizes, but exhibit noticeable performance degradation when scaling model size to 720M.

## Highlights & Insights
- **Large weight decay acts as an effective short-run accelerator**: Using $\lambda = 0.5$ (rather than 0.1) under a fixed learning rate suppresses weight norm growth and speeds up convergence in short runs, allowing even Signum and Lion to outperform standard AdamW.
- **Correcting decoupled weight decay in open-source tools**: Uncoupling weight decay from momentum buffers in Signum and adding 2D matrix decay to Muon (via D-Muon) converts otherwise fragile optimizers into robust, highly competitive baselines.
- **Re-tuning momentum horizons ($\beta_2, \beta_3$) for extended training**: When training horizons expand from Chinchilla optimality to tens of billions of tokens, increasing AdamW's $\beta_2$ from 0.95 to 0.999/0.9999 and AdEMAMix's $\beta_3$ from 0.999 to 0.9999 is essential to preserve smooth gradient accumulation.

## Limitations & Future Work
- **Downstream evaluation gap**: The study evaluates pretraining loss up to 720M parameters and ~50B tokens, but does not benchmark downstream few-shot or reasoning benchmarks, where loss reductions do not always translate linearly.
- **Distributed sharding integration**: Wall-clock and memory measurements focus on single-GPU and DDP settings; compatibility and communication overheads under FSDP, ZeRO-3, or Megatron tensor parallelism remain to be explored for memory-heavy state buffers (e.g., SOAP preconditioners, AdEMAMix dual momentum).

## Related Work & Insights
- **vs. Vyas et al. (SOAP, 2024)**: The original SOAP paper reported large gains over AdamW under 2M token batches. This benchmark demonstrates that this gap was inflated by suboptimal AdamW hyperparameters (10% decay, low weight decay, and z-loss); once properly tuned, AdamW matches or surpasses SOAP on longer horizons without eigenbasis wall-clock penalties.
- **vs. Keller Jordan et al. (Muon, 2024)**: Basic Muon is tailored for short nanoGPT speedruns and lacks 2D matrix weight decay. D-Muon's addition of weight decay and RMS scaling transforms it into a robust optimizer capable of outperforming AdamW across extensive training runs.

## Rating
- Novelty: ⭐⭐⭐⭐☆ [First comprehensive, controlled, compute-equalized benchmark of 11 modern optimizers for LLM pretraining]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [~30,000 GPU hours across 2,900 trained models, sweeping scales, batch sizes, warmup, schedulers, and weight decay]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous, transparent, and detailed exposition uncovering critical implementation flaws in prior literature]
- Value: ⭐⭐⭐⭐⭐ [High-impact reference providing actionable, empirical guidelines for pretraining optimizer selection and hyperparameter tuning]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Fantastic Pretraining Optimizers and Where to Find Them](../../ICLR2026/optimization/fantastic_pretraining_optimizers_and_where_to_find_them.md)
- [\[NeurIPS 2025\] DynaAct: Large Language Model Reasoning with Dynamic Action Spaces](../../NeurIPS2025/optimization/dynaact_large_language_model_reasoning_with_dynamic_action_spaces.md)
- [\[NeurIPS 2026\] Auditing Conformal Prediction for Language Models Under Inference-Time Model Shift](https://en.papernotes.org/NeurIPS2026/optimization/auditing_conformal_prediction_for_language_models_under_inference-time_model_shi/)
- [\[NeurIPS 2026\] Training for the Model You Return: Improving Optimization for Iterate-Averaged Language Models](https://en.papernotes.org/NeurIPS2026/optimization/training_for_the_model_you_return_improving_optimization/)
- [\[NeurIPS 2025\] Large Language Bayes](../../NeurIPS2025/optimization/large_language_bayes.md)

</div>

<!-- RELATED:END -->

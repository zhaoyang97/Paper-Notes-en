---
title: >-
  [Paper Note] Learned Relay Representations for Forward-Thinking Discrete Diffusion Models
description: >-
  [ICLR 2027][LLM (Other)][Discrete Diffusion] Introduces Learned Relay Representations (Relay), a differentiable per-token latent channel trained via truncated BPTT that eliminates the hard reset between masked diffusion denoising steps, improving accuracy and cutting NFE by up to 32% on Fast-dLLM v2.
tags:
  - ICLR 2027
  - "LLM (Other)"
  - Discrete Diffusion
  - Masked Diffusion Models
  - Truncated BPTT
date: 2026-12-19
content_hash: 6507d1e02f855377
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_nlp/learned_relay_representations_for_forward-thinking_discrete_diffusion_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_nlp/learned_relay_representations_for_forward-thinking_discrete_diffusion_models/) for clean math rendering, diagrams, and cross-venue search.

# Learned Relay Representations for Forward-Thinking Discrete Diffusion Models

**Conference**: ICLR 2027  
**arXiv**: [2605.22967](https://arxiv.org/abs/2605.22967)  
**OpenReview**: [https://openreview.net/forum?id=m2EFE8Uq8O](https://openreview.net/forum?id=m2EFE8Uq8O)  
**Area**: LLM (Other)  
**Keywords**: Discrete Diffusion, Masked Diffusion Models, Relay Representations, Truncated BPTT, Inference Acceleration  
**Web**: [https://en.papernotes.org/ICLR2027/llm_nlp/learned_relay_representations_for_forward-thinking_discrete_diffusion_models/](https://en.papernotes.org/ICLR2027/llm_nlp/learned_relay_representations_for_forward-thinking_discrete_diffusion_models/)  

## TL;DR
This paper proposes Learned Relay Representations (Relay), which adds a differentiable per-token additive channel between masked diffusion denoising steps and trains it end-to-end with truncated BPTT to eliminate the inter-step hard reset, advancing the accuracy-latency Pareto frontier on Sudoku planning and Fast-dLLM v2 code generation (up to 32% fewer NFEs).

## Background & Motivation
Masked Diffusion Models (MDMs) generate discrete sequences by iteratively unmasking tokens from a fully masked canvas, and have recently scaled effectively to large diffusion language models (DLMs) such as Fast-dLLM v2, Dream, and LLaDA. During each forward pass, the Transformer computes rich hidden representations at every position—including positions that remain masked—yet discards all of these continuous states at the end of the step, carrying forward only the newly committed discrete tokens. The authors term this the "hard reset" problem: every subsequent denoising pass must start over from the updated partially masked sequence alone, with no mechanism to accumulate intermediate continuous computation.

This bottleneck is especially costly for multi-step reasoning. Recurrent computation—unrolling a fixed-parameter model across steps—has been shown to expand the function class a model can express on hard reasoning tasks, and MDMs already execute many forward passes per generation; the hard reset is precisely what prevents that compute from being amortized. Recent works such as Loopholing and Residual Context Diffusion (RCD) pass prior hidden states back into the next step's input, but detach gradients across steps (stop-gradient), allowing the model only to *consume* whatever representations happen to remain rather than *generate* states tailored for future unmasking. Other lines of work (e.g., CADD, VADD) introduce continuous diffusion or VAE objectives, adding unnecessary training complexity when only discrete outputs are desired.

This paper's angle is to make MDMs explicitly "forward-thinking": equip each denoising step with a lightweight continuous carry channel and let downstream discrete cross-entropy losses directly shape what the current step writes into it. **Core idea: pass each step's final-layer hidden states forward through a per-token LayerNorm additive relay channel and train the recurrence end-to-end via $K=2$ truncated BPTT over teacher-forced on-policy rollouts, enabling latent chain-of-thought across denoising steps without altering inference-time decoding.**

## Method

### Overall Architecture
Relay augments the standard MDM discrete sequence trajectory into an augmented state trajectory $\bm{s}_k = (\bm{x}_{t_k}, \bm{h}_k)$, where $\bm{x}_{t_k}$ is the partially masked sequence at step $k$ and $\bm{h}_k$ is the continuous relay state carrying prior intermediate computation (initialized from all masks with $\bm{h}_0 = \bm{0}$). At each step, the model adds the LayerNorm-projected relay state to the current token embeddings and feeds the sum into the Transformer backbone; the resulting terminal hidden state $\bm{h}_{k+1}$ both produces logits $\bm{\ell}_k$ for unmasking and forwards into step $k+1$. During training, Relay unrolls $K=2$ steps using on-policy position selection with teacher-forced tokens and backpropagates through the relay channel; when scaling to block-diffusion DLMs (Fast-dLLM v2), relay updates are restricted to masked positions within the active block to preserve hierarchical KV caching.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: masked sequence x_k<br/>& prior relay state h_k"] --> B["Additive Relay Channel<br/>Emb(x_k) + LN_relay(h_k)"]
    B --> C["Transformer Backbone f_θ<br/>Outputs h_{k+1} & Logits ℓ_k"]
    C -->|Step-k unmasking| D["On-Policy Teacher-Forced Rollout<br/>Confidence selection, GT tokens (train)"]
    D -->|Forward x_{k+1} & h_{k+1}| B
    C -->|Sum K=2 masked CE loss| E["Truncated BPTT Across Denoising Steps<br/>Fixed discrete picks, grad via h path"]
    D -->|Scale to block-diffusion DLM| F["Block-Diffusion & KV-Cache Adaptation<br/>Update h on active masked slots only"]
```

### Key Designs

**1. Additive Relay Channel: carrying uncommitted continuous computation with negligible overhead**

To eliminate the hard reset without introducing heavy cross-step bridges that are difficult to optimize, Relay injects the previous step's terminal hidden state additively into the residual stream before layer zero. The relay module $R_\theta$ is simply an affine LayerNorm ($\text{LN}_{\text{relay}}$) applied to the previous hidden state:

$$\bm{h}_{k+1} = f_\theta\!\left(\text{Emb}_\theta(\bm{x}_{t_k}) + R_\theta(\bm{h}_k)\right), \quad \bm{\ell}_k = \text{UnEmb}_\theta(\bm{h}_{k+1})$$

This design adds almost no parameters (only 768 parameters on the 7M Sudoku Transformer) and leaves the inference-time unmasking schedule and sampling rules untouched. When training from scratch on Sudoku, $\text{LN}_{\text{relay}}$ uses PyTorch defaults ($\bm{\gamma}_{\text{relay}}=\mathbf{1}, \bm{\beta}_{\text{relay}}=\mathbf{0}$). When adapting pretrained Fast-dLLM v2, the authors zero-initialize the scale ($\bm{\gamma}_{\text{relay}}=\mathbf{0}$) so early forward passes behave like the unmodified base DLM before gradually activating the relay path. Ablations confirm that this simple additive carry substantially outperforms both bottleneck MLP and bottleneck cross-attention bridges.

**2. On-Policy Teacher-Forced Rollout: aligning training trajectories with inference while preventing error drift**

Standard MDM training samples independent uniform noise levels $t \sim \mathcal{U}(0,1)$, creating a mismatch with confidence-driven iterative unmasking at inference and offering no consecutive states to relay across. Relay instead rolls out $K$-step windows starting from an all-masked sequence under the model's own confidence-based unmasking policy $u(\cdot \mid \bm{\ell}_k, \bm{x}_{t_k})$, resetting to a fresh data point and zero relay state once all positions are unmasked.

Crucially, Relay decouples position selection from token commitment during training rollouts: the model's own logits choose which positions $\mathcal{U}_k$ to unmask, while the committed values at those positions are teacher-forced from the ground truth $\bm{x}_0$. Sampling tokens from the model's posterior instead would inject unrecoverable errors into later rollout steps, whereas teacher forcing avoids compounding errors while preserving the standard MDM optimal minimizer.

**3. Truncated BPTT Across Denoising Steps: explicitly training hidden states to help future predictions**

Merely forwarding $\bm{h}_k$ with a stop-gradient (`Relay (sg)`) trains the backbone to read prior features but gives it no gradient signal to write forward-looking representations. Relay sums the masked cross-entropy losses over each $K$-step window, treats the realized discrete unmasking choices as fixed ($\partial \bm{x}_{t_{k+1}} / \partial \bm{\ell}_k = 0$), and backpropagates gradients along the differentiable relay path $\bm{h}_k \to \bm{h}_{k+1}$. For the optimal two-step horizon ($K=2$), the gradient decomposes into immediate local cross-entropy terms plus a recurrent credit term:

$$\nabla_\theta (L_k + L_{k+1}) = \sum_{j=k}^{k+1} (\partial_\theta \bm{\ell}_j)\nabla_{\bm{\ell}_j} L_j(\bm{\ell}_j, \bm{x}_0) + (\partial_\theta \bm{h}_{k+1})\lambda_{k+1}$$

where $\lambda_{k+1} = (\partial_{\bm{h}_{k+1}} \bm{\ell}_{k+1})\nabla_{\bm{\ell}_{k+1}} L_{k+1}(\bm{\ell}_{k+1}, \bm{x}_0)$ is the downstream adjoint through the relay state. Horizon ablations show that $K=2$ suffices for temporal credit assignment: extending to $K \in \{3, 4\}$ yields flat or slightly worse accuracy, roughly triples pre-clip gradient norms, and causes occasional divergence at $K=4$.

**4. Block-Diffusion & KV-Cache Adaptation: seamless compatibility with accelerated DLMs**

Modern fast DLMs such as Fast-dLLM v2 combine BD3-LM-style block-autoregressive diffusion (doubled `[x_t || x_0]` attention topology) with hierarchical KV caching—read-only inter-block caches for completed blocks and an intra-block DualCache for the active block. Applying global sequence-wide relay updates would invalidate these cached keys and values. Relay introduces two targeted adaptations: first, it executes the $K=2$ relay rollout strictly within the active block while keeping previously decoded blocks frozen so their inter-block KV cache is reused unchanged; second, inside the active block it updates $\bm{h}$ only at still-masked positions, leaving already-committed sub-block entries untouched so intra-block sub-block KV caches remain valid.

### Loss & Training
Training optimizes only the expected sum of per-step masked discrete cross-entropy losses over the rollout trajectory, without any auxiliary continuous diffusion or reconstruction terms. For Sudoku-Extreme, a 4-layer 7M rotary Transformer ($d_{\text{model}}=384$, 6 heads) is trained from scratch for 300k steps (batch size 512, AdamW, 2k-step linear warmup, gradient clipping 0.5; learning rate printed as $5\times 10$ in the extracted text—⚠️ refer to the original paper for the exact exponent), with Gaussian noise $\mathcal{N}(0, 0.1)$ added to the confidence threshold $\tau=0.15$ during training rollouts. For Fast-dLLM v2 (1.5B), full-parameter adaptation runs for 200 optimizer steps at effective batch size 64 on two A100 80GB GPUs (DeepSpeed ZeRO-3, bf16, gradient checkpointing) over a 60k decontaminated 40/60 mixture of OpenCodeInstruct and OpenMathInstruct-2 capped at 2048 tokens.

A notable systems finding is that $K=2$ BPTT does not double peak training GPU memory on Fast-dLLM v2 (20.1 GiB for Relay vs. 21.2 GiB for vanilla SFT). Because vanilla SFT uses BD3-LM complementary masking that doubles the batch dimension, its `lm_head` cross-entropy backward allocates an fp32 gradient-of-logits buffer of roughly 4.6 GiB, whereas each Relay pass runs at the undoubled batch (2.3 GiB buffer), offsetting the ~5 GiB of extra live activations retained through the second forward pass.

## Key Experimental Results

### Main Results
Pretrained adaptation on Fast-dLLM v2 (1.5B) evaluated on HumanEval and MBPP (including EvalPlus Base/Plus suites) at block length 32, sub-block length 8, and confidence threshold $\tau=0.85$ (bold/underlined denote best/second-best among adapted models):

| Method | HumanEval Base↑ | HumanEval Plus↑ | HumanEval NFE↓ | MBPP Base↑ | MBPP Plus↑ | MBPP NFE↓ |
|--------|-----------------|-----------------|----------------|------------|------------|-----------|
| Fast-dLLM-v2 (1.5B) | 38.4% | 35.4% | 178.1 | 46.8% | 39.7% | 133.0 |
| Vanilla SFT | 38.4% | 34.1% | 130.7 | <u>43.9%</u> | 38.1% | 84.8 |
| Rollout | **42.7%** | **39.6%** | 118.4 | **46.6%** | <u>39.9%</u> | **76.6** |
| Relay (sg) | 38.4% | 35.4% | <u>104.4</u> | 43.1% | 39.2% | 80.1 |
| Relay | <u>42.1%</u> | <u>37.2%</u> | **88.3** | **46.6%** | **41.5%** | <u>78.8</u> |

Exact match and mean NFE on Sudoku-Extreme (7M model, 2,000 test puzzles, mean ± s.d. across 3 seeds, $\tau=0.15$) on both the unfiltered split and the deduction-only cohort (Advanced/Master heuristics without recursive backtracking):

| Objective | Tying | Unfiltered Acc (%)↑ | Unfiltered NFE↓ | Deduction-Only Acc (%)↑ | Deduction-Only NFE↓ |
|-----------|-------|---------------------|-----------------|-------------------------|---------------------|
| MLM | ✓ | 20.27±0.25 | 13.76±0.56 | 32.23±1.87 | 9.27±0.17 |
| Rollout | ✓ | 38.70±2.09 | 12.54±0.31 | 52.93±3.08 | 10.45±0.33 |
| Relay (sg) | ✓ | 58.42±0.11 | 7.62±0.05 | 70.75±0.92 | 6.13±0.09 |
| Relay | ✓ | **62.67±2.40** | 7.43±0.18 | **76.42±2.47** | 5.86±0.08 |
| Relay | × | 62.07±0.70 | **7.20±0.18** | 73.10±2.64 | **5.80±0.08** |

### Ablation Study
Carry-mechanism ablations (single seed, $\tau=0.15$) and truncated-BPTT unroll horizon ablations (51,200-puzzle validation prefix exact match and 2,000-puzzle NFE) on Sudoku-Extreme:

| Ablation Axis | Config | Exact Match | NFE / Stability Note |
|---------------|--------|-------------|----------------------|
| Carry mechanism | Additive carry + BPTT (Relay) | **65.1%** | Simplest and highest accuracy |
| Carry mechanism | Bottleneck MLP bridge + BPTT | 62.3% | -2.8 pp vs. additive carry |
| Carry mechanism | Bottleneck cross-attention + BPTT | 46.9% | Large drop (-18.2 pp) |
| Carry mechanism | Additive carry + stop-grad (Relay sg) | 60.4% | -4.7 pp without cross-step BPTT |
| BPTT horizon | $K=2$ | **64.8±1.0%** | NFE 7.12±0.15; grad norm 0.56±0.06 at 300k |
| BPTT horizon | $K=3$ | 64.4±0.6% | NFE 7.46±0.29; grad norm 0.93±0.09 at 300k |
| BPTT horizon | $K=4$ | 63.6±1.3% | NFE 7.21±0.12; grad norm 1.66±0.19, 1/6 diverged |

### Key Findings
- **All three components compound constructively**: On Sudoku-Extreme, switching from uniform MLM to on-policy rollouts jumps accuracy from 20.27% to 38.70%; adding the stop-gradient relay (`Relay (sg)`) leaps to 58.42% while nearly halving NFE; enabling $K=2$ BPTT pushes accuracy further to 62.67% (and +5.67 pp to 76.42% on deduction-only puzzles) at the lowest NFE.
- **BPTT improves constraint consistency under aggressive parallel unmasking**: At $\tau=0.15$ on the deduction-only cohort, Relay produces fully legal final boards 74.8% of the time versus 70.7% for `Relay (sg)` (+4.1 pp) and incurs 15% fewer row/column/box violations (0.90 vs. 1.06 per puzzle), allowing the model to commit more cells per step without breaking global rules.
- **Pareto-optimal accuracy-latency gains at DLM scale**: On Fast-dLLM v2, Relay beats Vanilla SFT on HumanEval by +3.7 pp (Base) and +3.1 pp (Plus) while cutting NFE by 32% (88.3 vs. 130.7). Compared to Rollout, Relay achieves nearly matching HumanEval accuracy at 25% fewer NFEs and posts the highest MBPP Plus score (41.5%) among all adapted methods.
- **Embedding weight tying has a mild effect**: Tying $\text{Emb}_\theta$ and $\text{UnEmb}_\theta$ yields at most a 3.5 pp improvement on Sudoku, suggesting the residual stream has ample capacity to carry both token-prediction and relay features simultaneously.

## Highlights & Insights
- **Zero-initialized LayerNorm carry enables painless DLM adaptation**: Instead of adding cross-attention bridges or auxiliary continuous diffusion losses, a single affine LayerNorm with zero-initialized scale smoothly adapts a pretrained block-diffusion LLM into a recurrent forward-thinking model with virtually zero parameter overhead.
- **Structural memory-peak cancellation under BD3-LM training**: The layer-by-layer GPU memory profile cleanly demystifies why $K=2$ BPTT does not double peak memory against vanilla SFT—avoiding complementary-mask batch doubling halves the binding `lm_head` fp32 gradient spike, balancing out the retained activations from the first pass.
- **Natural substrate for latent chain-of-thought in non-autoregressive models**: Because MDMs already perform iterative forward passes, reconnecting their discarded hidden states via truncated BPTT turns existing inference compute into recurrent latent reasoning, a recipe readily transferable to discrete image (VQ/MaskGIT) and molecular diffusion models.

## Limitations & Future Work
- **Training throughput and per-step overhead**: Although peak GPU memory matches vanilla SFT, $K=2$ BPTT still requires two forward passes and cross-step backpropagation per update, increasing wall-clock training time; at inference, reading and writing the relay tensor adds a slight per-step overhead that relies on NFE reduction for net latency gains.
- **Limited LLM-scale evaluation breadth**: Pretrained adaptation is only tested on a 1.5B model for 200 steps and evaluated on HumanEval and MBPP (math benchmarks are not reported despite 60% of the fine-tuning mix being OpenMathInstruct-2); scaling behavior at 7B+ parameters and longer reasoning horizons remains open.
- **Interpretability of relay representations**: While Sudoku legality diagnostics indirectly show that $\bm{h}_k$ encodes global constraints, probing or steering the relay state directly to understand what latent reasoning it stores is left for future work.

## Related Work & Insights
- **vs Loopholing / Residual Context Diffusion (RCD)**: Both inject prior hidden states or residuals into the next denoising step to bypass the "sampling wall," corresponding to the stop-gradient `Relay (sg)` ablation; Relay goes further by training the relay channel end-to-end with truncated BPTT, demonstrably reducing constraint violations and NFE.
- **vs MetaState**: MetaState attaches a fixed-size persistent working memory to frozen dLLMs trained across multi-step rollouts, whereas Relay reuses per-token terminal hidden states via an additive LayerNorm channel with full-parameter adaptation, preserving direct token-aligned spatial correspondence.
- **vs CADD / Soft-Masked Diffusion / VADD**: These methods carry continuous information via continuous embedding diffusion, recycled soft token distributions, or VAE latents, whereas Relay relies purely on standard discrete cross-entropy supervision.

## Rating
- Novelty: ⭐⭐⭐⭐☆ End-to-end truncated BPTT over a per-token MDM relay channel directly resolves the hard reset problem, and the block-diffusion/KV-cache adaptation is thoughtfully engineered.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong progression from 7M Sudoku ablations, legality analysis, and $K$-horizon gradient stability to 1.5B Fast-dLLM v2 adaptation and memory profiling, though math benchmarks and larger LLM scales are missing.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp framing of the hard reset problem, restrained and clear derivations, and transparent systems-level memory analysis.
- Value: ⭐⭐⭐⭐☆ Drop-in compatible with modern block-diffusion and KV-caching DLMs while cutting NFE by up to 32%, making it highly practical for efficient discrete diffusion language modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Online Class Posteriors for Interpretable and Controllable Discrete Diffusion](online_class_posteriors_for_interpretable_and_controllable_discrete_diffusion.md)
- [\[ICLR 2027\] On Trajectory-Aware Training for Masked Diffusion Language Models](on_trajectory-aware_training_for_masked_diffusion_language_models.md)
- [\[ICLR 2027\] Clock Diffusion: Efficient Semi-Autoregressive Continuous Diffusion Language Models](clock_diffusion_efficient_semi-autoregressive_continuous_diffusion_language_mode.md)
- [\[ICLR 2027\] Fine-Tuning Diffusion Language Models with Context Selection and Target Weighting](fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin.md)
- [\[ICLR 2027\] Self-Conditioned Flow Map Language Models via Fixed-Point Flows](self-conditioned_flow_map_language_models_via_fixed-point_flows.md)

</div>

<!-- RELATED:END -->

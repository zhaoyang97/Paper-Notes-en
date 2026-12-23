---
title: >-
  [Paper Note] DMax: Aggressive Parallel Decoding for dLLMs
description: >-
  [NeurIPS 2026][LLM (Other)][diffusion language models] DMax mitigates cascading error accumulation in masked diffusion language models under aggressive parallel decoding by unifying on-policy uniform training with confidence-weighted soft parallel decoding, boosting tokens per forward pass (TPF) on GSM8K from 2.04 to 5.48 with zero loss in generation accuracy.
tags:
  - "NeurIPS 2026"
  - "LLM (Other)"
  - "diffusion language models"
  - "parallel decoding"
  - "on-policy uniform training"
  - "soft parallel decoding"
  - "self-revision"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/dmax_aggressive_parallel_decoding_for_dllms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/dmax_aggressive_parallel_decoding_for_dllms/) for clean math rendering, diagrams, and cross-venue search.

# DMax: Aggressive Parallel Decoding for dLLMs

**Conference**: NeurIPS 2026  
**arXiv**: [2604.08302](https://arxiv.org/abs/2604.08302)  
**Code**: [https://github.com/czg1225/DMax](https://github.com/czg1225/DMax)  
**Area**: LLM (Other)  
**Keywords**: diffusion language models, parallel decoding, on-policy uniform training, soft parallel decoding, self-revision  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/dmax_aggressive_parallel_decoding_for_dllms/](https://en.papernotes.org/NeurIPS2026/llm_nlp/dmax_aggressive_parallel_decoding_for_dllms/)  

## TL;DR
DMax mitigates cascading error accumulation in masked diffusion language models under aggressive parallel decoding by unifying on-policy uniform training with confidence-weighted soft parallel decoding, boosting tokens per forward pass (TPF) on GSM8K from 2.04 to 5.48 with zero loss in generation accuracy.

## Background & Motivation
Diffusion language models (dLLMs) have emerged as a promising alternative to autoregressive language models by breaking sequential generation constraints and decoding multiple token positions in parallel. However, in existing masked diffusion language models (MDLMs), pushing for higher decoding parallelism—such as by lowering confidence thresholds—leads to severe degradation in generation quality. The root bottleneck lies in the standard binary mask-to-token decoding mechanism: once a masked position is decoded into a discrete token, that prediction is permanently fixed and treated as immutable context for all subsequent denoising steps, leaving no mechanism to revise early mistakes.

This one-way commitment becomes catastrophic under highly parallel decoding. When dozens of tokens are simultaneously predicted in a single forward pass, local mispredictions and hallucinations are inevitable. Unlike speculative decoding paradigms that provide explicit verification and rollback mechanisms, standard MDLMs allow early errors to immediately contaminate the context of future denoising steps. This triggers cascading error accumulation and ultimately leads to complete semantic collapse. While uniform diffusion language models (UDLMs) allow continuous token-to-token denoising across all positions, initializing decoding from uniformly random vocabulary tokens leads to severe instability because random noise lies far off the natural language manifold; moreover, uniform vocabulary noise creates a major distribution mismatch with the model's actual inference-time errors.

To overcome both the irrevocability of MDLMs and the instability of UDLMs, DMax reformulates the binary discrete decoding process into a self-revising continuous trajectory in embedding space. **The core idea is to train the model on on-policy noisy rollouts sampled from its own predictive distribution to bridge the train-inference gap (OPUT), while representing intermediate decoding states as soft interpolations between predicted token embeddings and mask embeddings (SPD) to propagate predictive uncertainty and empower robust iterative self-correction.**

## Method

### Overall Architecture
DMax adopts a block-wise semi-autoregressive diffusion framework. For each block of length $B$, the sequence is initialized to a fully masked state to preserve the clean, stable denoising onset characteristic of MDLMs. Throughout subsequent iterations, the model iteratively predicts remaining masks while actively re-evaluating and refining previously decoded positions within the block. The pipeline is driven by two interdependent innovations: On-Policy Uniform Training (OPUT) during post-training, which equips the pretrained MDLM with self-corrective capabilities on its own prediction errors, and Soft Parallel Decoding (SPD) during inference, which represents intermediate states as uncertainty-weighted hybrid embeddings under contiguous prefix filtering and dual convergence criteria.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Block Initialization<br/>Set all block positions to e_mask"] --> B["On-Policy Uniform Training OPUT<br/>Sample noisy sequences from model rollouts"]
    B --> C["Soft Parallel Decoding SPD<br/>Interpolate predicted embeddings and e_mask"]
    C --> D["Contiguous Prefix Promotion<br/>Prevent unreliable right-side tokens from contaminating left"]
    D --> E["Dual Convergence Check<br/>Consecutive Top-1 consistency or confidence threshold"]
    E -->|Not Converged| C
    E -->|Converged| F["Commit final tokens and advance to next block"]
```

### Key Designs

**1. On-Policy Uniform Training (OPUT): Bridging the Train-Inference Mismatch via Self-Generated Errors**

Standard UDLM training samples random tokens uniformly across the entire vocabulary to corrupt clean sequences. However, these random tokens fall far outside the natural language manifold, forcing the model to expend substantial modeling capacity merely mapping arbitrary vocabulary tokens back toward coherent text. More critically, inference-time errors in parallel decoding arise from the model's own predictive distribution rather than uniform noise, creating a catastrophic distribution mismatch. OPUT resolves this tension by sampling noisy training inputs directly on-policy from the model's own predictions.

At each training iteration, given a clean sequence $x_0 \sim \mathcal{D}$ and a corruption level $t \sim \text{Uniform}(t_l, t_h)$, a masked sequence $x_t^{(m)}$ is constructed by masking tokens with probability $t$. Feeding $x_t^{(m)}$ into the model $M_\theta$, all masked positions are predicted in parallel and sampled on-policy to form the predicted noisy sequence $x_t^{(p)}$:

$$x_{t}^{(p),i}=\begin{cases}x_{t}^{(m),i},&\text{if }x_{t}^{(m),i}\neq\texttt{[MASK]}\\\hat{x}^{i}\sim p_{\theta}(\cdot\mid x_{t}^{(m)}),&\text{if }x_{t}^{(m),i}=\texttt{[MASK]}\end{cases}$$

Two separate forward passes are then performed using $x_t^{(m)}$ and $x_t^{(p)}$ as inputs, and both outputs are supervised against the clean target $x_0$ across all token positions via cross-entropy:

$$\mathcal{L}_{\mathrm{on\mbox{-}policy}} = \mathcal{L}_{\mathrm{mask}} + \mathcal{L}_{\mathrm{pred}} = -\sum_{i=1}^L \log p_\theta^{(m)}(x_0^i \mid x_t^{(m)}) - \sum_{i=1}^L \log p_\theta^{(p)}(x_0^i \mid x_t^{(p)})$$

By explicitly supervising the model on its own self-generated errors, OPUT preserves the baseline mask-denoising capability while instilling robust self-corrective behavior under realistic inference error distributions.

**2. Soft Parallel Decoding (SPD): Uncertainty-Aware Hybrid State Interpolation in Embedding Space**

While OPUT equips the model with self-correction capabilities, highly parallel decoding can still suffer when multiple correlated errors occur simultaneously within a single block. SPD tackles this challenge by relaxing discrete intermediate commitments into soft continuous embeddings that explicitly propagate uncertainty across iterative refinement rounds.

For each decoded token position $j \in \mathcal{T}^{(t)}$ within the block, let $y_j^{(t-1)}$ denote the top-1 predicted token from the previous step with confidence probability $\pi_j^{(t-1)}$. SPD assigns the residual probability mass $1 - \pi_j^{(t-1)}$ to the mask embedding $\mathbf{e}_{\mathrm{mask}}$, which naturally represents maximal uncertainty, forming an unnormalized hybrid embedding:

$$\tilde{\mathbf{h}}_j^{(t)} = \pi_j^{(t-1)} \mathbf{e}(y_j^{(t-1)}) + (1 - \pi_j^{(t-1)}) \mathbf{e}_{\mathrm{mask}}$$

To eliminate vector magnitude distortion and prevent norm collapse in high-dimensional embedding space, SPD renormalizes the hybrid embedding so that its $\ell_2$-norm matches the probability-weighted sum of the original component norms:

$$\mathbf{h}_j^{(t)} = \frac{\tilde{\mathbf{h}}_j^{(t)}}{\|\tilde{\mathbf{h}}_j^{(t)}\|_2} \left( \pi_j^{(t-1)} \|\mathbf{e}(y_j^{(t-1)})\|_2 + (1 - \pi_j^{(t-1)}) \|\mathbf{e}_{\mathrm{mask}}\|_2 \right)$$

This formulation provides downstream attention layers with an explicit confidence prior: highly confident tokens behave like discrete embeddings, whereas low-confidence positions lean toward the mask embedding, directing the denoising dynamics to prioritize revising uncertain locations without introducing disruptive noise.

**3. Contiguous Prefix Promotion and Dual Convergence Criteria: Enforcing Causal Flow and Fast Exit**

To prevent speculative, low-confidence predictions on the right side of a block from corrupting earlier tokens still under formation, SPD enforces a strict left-to-right scan: within the masked region, only the **longest contiguous prefix** whose confidence exceeds the decoding threshold $\tau_{\mathrm{dec}}$ is promoted into token status. Once a position fails the threshold, all positions to its right remain masked. If no position meets the threshold, only the single leftmost mask token is promoted, ensuring monotonic forward decoding progress.

For block termination, DMax deploys dual convergence criteria: (1) Consistency convergence, where top-1 predictions across all positions in the block remain identical for two consecutive steps; and (2) Confidence convergence, where every token's prediction confidence exceeds the high acceptance threshold $\tau_{\mathrm{acc}}$ (default 0.9). Meeting either condition triggers immediate commitment of the block, bypassing redundant forward iterations.

### Loss & Training
The framework is built upon the open-source LLaDA-2.0-mini foundation model. Full-parameter fine-tuning is performed on 8 H200 GPUs for 2 epochs with cosine learning rate decay (initial learning rate $2 \times 10^{-6}$, batch size 8, fixed mask ratio 0.75, block size 32). To avoid additional GPU memory overhead, masked noisy sequences and predicted noisy sequences are optimized in alternating steps within the same epoch rather than in a single joint forward-backward pass. Training data is constructed purely via self-distillation: prompts from public math and code datasets are passed to the base model with a conservative confidence threshold of 0.95, yielding 0.7M math samples and 1.0M code samples without relying on any external teacher model.

## Key Experimental Results

### Main Results
On standard mathematical reasoning and code generation benchmarks, DMax achieves substantial gains in decoding speed while strictly preserving or slightly surpassing baseline accuracy (evaluated on 2 H200 GPUs with Tensor Parallelism at batch size 1):

| Benchmark | Method | TPF ↑ | TPS (tokens/s) ↑ | Accuracy (Acc.) ↑ | AUP Score ↑ |
|---|---|---|---|---|---|
| **GSM8K** | LLaDA-2.0-mini | 2.04 | 512 | 92.6% | 340 |
| GSM8K | Hierarchical Decoding | 2.44 | 577 | 91.6% | 357 |
| GSM8K | dParallel SFT | 2.79 | 721 | 92.3% | 395 |
| GSM8K | Uniform Diffusion Training | 2.26 | 493 | 68.7% | 0 |
| GSM8K | **DMax-Math (Ours)** | **5.48** | **1258** | **92.1%** | **557** |
| **MATH500** | LLaDA-2.0-mini | 2.58 | 626 | 75.8% | 257 |
| MATH500 | Hierarchical Decoding | 3.01 | 669 | 73.0% | 268 |
| MATH500 | dParallel SFT | 3.42 | 823 | 75.8% | 310 |
| MATH500 | Uniform Diffusion Training | 2.43 | 530 | 33.6% | 0 |
| MATH500 | **DMax-Math (Ours)** | **5.94** | **1286** | **75.4%** | **507** |
| **Minerva-Algebra** | LLaDA-2.0-mini | 3.01 | 755 | 91.4% | 363 |
| Minerva-Algebra | **DMax-Math (Ours)** | **7.03** | **1492** | **91.5%** | **658** |
| **HumanEval-Instruct** | LLaDA-2.0-mini | 4.38 | 1044 | 84.2% | 369 |
| HumanEval-Instruct | **DMax-Coder (Ours)** | **7.36** | **1557** | **83.5%** | **637** |
| **MBPP-Instruct** | LLaDA-2.0-mini | 2.71 | 662 | 80.6% | 276 |
| MBPP-Instruct | **DMax-Coder (Ours)** | **5.86** | **1264** | **79.2%** | **482** |

### Ablation Study
The ablation study on GSM8K under varying decoding thresholds $\tau_{\mathrm{dec}}$ highlights the complementary roles of on-policy rollout, prefix constraints, and hybrid soft embeddings (setting $\tau_{\mathrm{dec}}=0.0$ corresponds to full block-parallel decoding where all masks are released simultaneously):

| On-Policy Rollout | Contiguous Prefix | Hybrid Soft Embedding (SPD) | $\tau_{\mathrm{dec}}=0.95$ (TPF / Acc) | $\tau_{\mathrm{dec}}=0.50$ (TPF / Acc) | $\tau_{\mathrm{dec}}=0.0$ (TPF / Acc) |
|---|---|---|---|---|---|
| - | - | - | 2.04 / 92.6% | 4.47 / 78.0% | 7.86 / 0.9% |
| - | ✓ | ✓ | 1.04 / 0.0% | 1.73 / 0.0% | 5.39 / 0.0% |
| ✓ | - | - | 2.95 / 92.6% | 5.14 / 90.1% | 5.89 / 68.2% |
| ✓ | ✓ | - | 2.85 / 93.0% | 5.28 / 91.3% | 5.89 / 68.2% |
| ✓ | - | ✓ | 3.25 / 92.8% | 5.64 / 91.4% | 6.01 / 90.4% |
| **✓** | **✓** | **✓** | **3.00 / 93.3%** | **5.48 / 92.1%** | **6.01 / 90.4%** |

### Key Findings
- **OPUT is a strict prerequisite for soft parallel decoding**: Directly feeding hybrid soft embeddings into an untrained base model (row 2) results in catastrophic collapse across all thresholds ($0.0\%$ accuracy). The model must first learn through OPUT to map both mask tokens and self-generated predictions toward correct targets before intermediate interpolations become meaningful.
- **Robustness under extreme decoding parallelism**: Under the extreme setting of $\tau_{\mathrm{dec}}=0.0$, the original MDLM degrades completely to $0.9\%$ accuracy due to runaway error accumulation. OPUT alone recovers accuracy to $68.2\%$, while pairing OPUT with SPD reaches $90.4\%$ accuracy, demonstrating that soft uncertainty propagation effectively stabilizes multi-token parallel decoding.
- **Accuracy gains at low parallelism**: As documented in Table 2 of the paper, in conservative decoding regimes DMax actually improves accuracy over the base model across GSM8K (+0.8%), MATH500 (+2.2%), and HumanEval (+3.0%), as its self-revision mechanism enables it to repair isolated missteps that would otherwise derail the generation trajectory.

## Highlights & Insights
- **Relaxing discrete commitments into continuous geometric representations**: Interpolating predicted token embeddings with the mask embedding smoothly injects the mask's intrinsic maximal-uncertainty prior into intermediate decoding states without modifying underlying model architectures.
- **On-policy rollouts bridge the manifold gap**: Replacing uniform random noise with the model's own real-time predictive distribution aligns training corruptions precisely with the error patterns encountered during inference.
- **Fully autonomous self-distillation**: By generating all training targets using the base model under conservative decoding thresholds, DMax achieves significant speedups and self-correction capabilities entirely without external teacher supervision.

## Limitations & Future Work
- **Block-level error containment**: Soft parallel decoding operates semi-autoregressively within local blocks ($B=32$); once a block is finalized, cross-block errors remain uncorrectable, leaving global narrative revision unaddressed.
- **Training compute overhead**: OPUT requires generating on-policy rollouts and executing two forward passes per sample, roughly doubling the per-step post-training compute compared to standard supervised fine-tuning.
- **Dynamic entropy-aware thresholds**: Future research could investigate dynamic adaptation of $\tau_{\mathrm{dec}}$ and $\tau_{\mathrm{acc}}$ conditioned on local token entropy to maximize throughput on easy tokens while retaining caution on complex reasoning steps.

## Related Work & Insights
- **vs. Conventional MDLMs (LLaDA / Dream)**: Standard masked diffusion models enforce irreversible binary decoding transitions, causing performance to drop sharply under aggressive parallelism; DMax introduces embedding-space self-revision to break this trade-off.
- **vs. Conventional UDLMs (Uniform Diffusion)**: Traditional uniform diffusion models suffer from severe distribution mismatch and unstable training due to off-manifold uniform noise; DMax eliminates this mismatch through on-policy rollouts.
- **vs. Speculative Decoding**: Speculative decoding requires orchestrating separate draft and target models alongside rollback verification; DMax unifies speculative generation, confidence evaluation, and self-correction within a single model's native denoising dynamics.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant integration of on-policy rollouts and continuous soft embeddings to solve error accumulation in diffusion models.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across math and coding benchmarks with detailed ablations across multiple decoding thresholds.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition, insightful theoretical motivation, and intuitive pipeline schematics.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational milestone for deploying diffusion language models in high-throughput production environments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Dependency-Guided Parallel Decoding in Discrete Diffusion Language Models](dependency_guided_parallel_decoding_in_discrete_diffusion_language_models.md)
- [\[NeurIPS 2026\] Confidence-Based Decoding is Provably Efficient for Diffusion Language Models](confidence_based_decoding_is_provably_efficient_for_diffusion_language_models.md)
- [\[NeurIPS 2026\] Depth Exploration for LLM Decoding](https://en.papernotes.org/NeurIPS2026/llm_nlp/depth_exploration_for_llm_decoding/)
- [\[NeurIPS 2026\] On the Nature of Attention Sink that Shapes Decoding Strategy in Omni-LLMs](on_the_nature_of_attention_sink_that_shapes_decoding_strategy_in_omni-llms.md)
- [\[NeurIPS 2026\] Constrained Decoding for Diffusion Language Models via Efficient Inference over Finite Automata](constrained_decoding_for_diffusion_language_models_via_efficient_inference_over.md)

</div>

<!-- RELATED:END -->

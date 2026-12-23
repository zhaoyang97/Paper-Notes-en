---
title: >-
  [Paper Note] From Next-Token to Next-Block: A Principled Adaptation Path for Diffusion LLMs
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][LLM Efficiency][Diffusion Language Models] Adapts autoregressive checkpoints to block-diffusion models via context-causal attention, parallel one-pass training, auxiliary AR loss, and gradual block growth, yielding NBDiff-7B.
tags:
  - NeurIPS 2026
  - LLM Efficiency
  - Diffusion Language Models
  - Block Diffusion
  - Autoregressive Adaptation
date: 2026-10-26
content_hash: 9bb106ae6273ea0c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_efficiency/from_next-token_to_next-block_a_principled_adaptation_path_for_diffusion_llms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_efficiency/from_next-token_to_next-block_a_principled_adaptation_path_for_diffusion_llms/) for clean math rendering, diagrams, and cross-venue search.

# From Next-Token to Next-Block: A Principled Adaptation Path for Diffusion LLMs

**Conference**: NeurIPS 2026  
**arXiv**: [2512.06776](https://arxiv.org/abs/2512.06776)  
**Code**: [https://github.com/YuchuanTian/NBDiff](https://github.com/YuchuanTian/NBDiff)  
**Area**: LLM Efficiency  
**Keywords**: Diffusion Language Models, Autoregressive Adaptation, Block-Diffusion, Context-Causal Attention, Gradual Block Growth  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_efficiency/from_next-token_to_next-block_a_principled_adaptation_path_for_diffusion_llms/](https://en.papernotes.org/NeurIPS2026/llm_efficiency/from_next-token_to_next-block_a_principled_adaptation_path_for_diffusion_llms/)  

## TL;DR

This paper frames the adaptation of autoregressive (AR) LLMs into diffusion models as a continuous progression under the Block-Diffusion paradigm, introducing context-causal attention, a one-pass parallel training mask with auxiliary AR guidance, and a gradual block growth curriculum to deliver NBDiff-7B, a state-of-the-art 7B diffusion model with 32K context and strong reasoning.

## Background & Motivation

While AutoRegressive (AR) Large Language Models dominate contemporary AI applications due to their exceptional causal sequence generation, their sequential token-by-token decoding imposes a severe inference latency bottleneck and memory bandwidth bound. Discrete Diffusion Language Models (DLMs) have emerged as an appealing alternative because they enable parallel token denoising, unlocking substantially higher generation throughput and lower wall-clock latency. However, pretraining masked diffusion models from scratch at scale is prohibitively expensive and inherently sample-inefficient. Unlike AR pretraining where every token provides next-token supervision, masked diffusion only derives gradient signals from corrupted tokens, making optimization significantly harder. This naturally motivates adapting mature, open-source AR checkpoints into diffusion generators to inherit their foundational knowledge at low cost.

Existing adaptation techniques suffer from fundamental structural limitations. Early paradigms (such as DiffuLLaMA) targeted Full-Sequence Diffusion by progressively opening causal attention masks into fully bidirectional masks via random annealing. In longer sequence regimes, this approach introduces severe training instability because allowing earlier tokens to randomly attend to arbitrary future tokens provides noisy, incomplete context and destabilizes gradient dynamics. More recent works explore semi-autoregressive Block-Diffusion—decoding tokens block by block—yet they typically transplant AR weights directly without addressing the core representational mismatch, while suffering from severe training token waste due to naive random block-cropping schedules.

To resolve these challenges, this paper recognizes that AR decoding is mathematically equivalent to a degenerate Block-Diffusion model with a block size of 1. Consequently, adapting AR models to diffusion should not be an abrupt, ill-conditioned switch, but rather a principled, smooth trajectory along a spectrum of block sizes. **The core idea is to establish Block-Diffusion as both the transition path and the final destination, preserving strict causal inductive biases in historical context, training all blocks concurrently via a structured four-quadrant mask with auxiliary AR guidance, and gradually expanding generation block sizes from 1 to 32.**

## Method

### Overall Architecture

The proposed adaptation framework establishes an end-to-end smooth pathway from pretrained AR checkpoints to high-throughput Block-Diffusion models. The pipeline is grounded in three distinct virtues of Block-Diffusion: training stability across long sequences (circumventing the combinatorial explosion of full-sequence masking spaces), efficient inference with reusable KV caching (freezing confirmed past blocks and only denoising the active trailing block), and strong structural alignment with the AR inductive bias.

During adaptation training, the model processes a concatenated sequence comprising a noised view and a clean context view. A structured four-quadrant attention mask $\mathbf{M}_{\text{all}}$ enables the model to compute bidirectional denoising predictions across all masked blocks in a single forward pass while concurrently executing causal next-token predictions on the clean branch. Meanwhile, the active generation block size is dynamically grown via an integer-power curriculum, smoothly interpolating from single-token autoregression ($b=1$) to the target parallel block size ($b=32$) without destabilizing model representations.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Source AR Checkpoint<br/>block_size=1"] --> B["Context-Causal Attention Mechanism<br/>Strict causality maintained for committed context"]
    B --> C["Structured Parallel Training Pipeline<br/>Concatenating noised and clean sequences into 2L"]
    C --> D["Auxiliary AR Loss Guidance<br/>Free next-token regularization on clean context"]
    D --> E["Gradual Block Growth Curriculum<br/>Doubling block size from 1 to 32"]
    E --> F["NBDiff-7B Generator<br/>KV Cache reuse & 32K context reasoning"]
```

### Key Designs

**1. Context-Causal Attention Mechanism: Preserving historical causal inductive biases**

Conventional block-diffusion approaches (termed Block-Causal) enforce bidirectional attention within every block, including all previously generated, finalized context blocks. The authors discover that unfreezing bidirectional attention inside historical blocks catastrophically degrades adaptation performance, especially on multi-step math and coding reasoning. Because historical blocks serve as stable conditioning context, bidirectional leakage inside past blocks destroys the strict causal representations established during AR pretraining and injects spurious local dependencies into finalized content. In response, this paper proposes Context-Causal attention: for the prompt and all previously committed blocks, attention remains strictly causal (lower-triangular), ensuring that each token attends solely to itself and its predecessors. Fully bidirectional attention is strictly confined to the single active block currently undergoing iterative denoising. This design preserves AR priors while granting maximal parallel refinement freedom to the active generation window.

**2. Structured Parallel Training Pipeline: Unlocking all-block supervision in a single forward pass**

Standard block-diffusion training randomly crops sequences and applies denoising supervision to a single trailing block, discarding the remainder of the sequence and leading to dismal token utilization compared to AR training. To train all blocks in parallel without multiple forward passes, the authors concatenate the noised sequence $x_t$ with the clean sequence $x$ into a joint input $x_{\text{all}} = x_t \oplus x$ of length $2L$, governed by a structured block-matrix mask $\mathbf{M}_{\text{all}}$:
$$
\mathbf{M}_{\text{all}}=\begin{bmatrix}\mathbf{M}_{\text{BD}}&\mathbf{M}_{\text{OBC}}\\
\mathbf{0}&\mathbf{M}_{\text{CC}}\end{bmatrix}
$$
Here, $\mathbf{M}_{\text{BD}}$ specifies block-diagonal self-attention within the noised view, permitting bidirectional interaction strictly within each corrupted block; $\mathbf{M}_{\text{OBC}}$ is an offset block-causal mask allowing corrupted tokens to attend to clean blocks strictly preceding their own block index; the bottom-left submatrix is strictly zero to prevent clean tokens from reading noised tokens; and $\mathbf{M}_{\text{CC}}$ enforces context-causal (lower-triangular) attention across the clean sequence. This formulation allows all blocks to be supervised simultaneously against pristine prior context in one forward call, dramatically maximizing data efficiency and stabilizing optimization.

**3. Auxiliary AR Loss Guidance: Free trajectory regularization along the adaptation path**

In the joint concatenated forward pass, logits on the clean context branch $\mathcal{C}$ originally served merely as key-value context providers for the noised branch. As the model adapts toward masked diffusion, unconstrained parameter drift can cause catastrophic forgetting of core language modeling capabilities. Because the clean branch natively operates under the context-causal mask $\mathbf{M}_{\text{CC}}$, the authors attach a standard language modeling head to compute an auxiliary autoregressive next-token loss:
$$
\mathcal{L}_{\mathrm{AR}}(\theta)=\mathbb{E}\Bigg[-\sum_{i\in\mathcal{C}}\log p_{\theta}\!\big(x_{i+1}\mid x_{\leq i};\,\mathbf{M}_{\mathrm{CC}}\big)\Bigg]
$$
This loss is blended with the parallel masked diffusion loss $\mathcal{L}_{\mathrm{MDM}}(\theta)$ with scaling factor $\lambda \ge 0$: $\mathcal{L}_{\mathrm{total}}(\theta) = \mathcal{L}_{\mathrm{MDM}}(\theta) + \lambda \mathcal{L}_{\mathrm{AR}}(\theta)$. Because the hidden states of the clean branch are computed during the shared forward pass anyway, evaluating $\mathcal{L}_{\mathrm{AR}}$ requires virtually zero extra computation, acting as an anchor that regularizes the adaptation trajectory and guarantees text coherence.

**4. Gradual Block Growth Curriculum: Smooth progression from next-token to next-block generation**

Jumping directly from single-token autoregression ($b=1$) to large-block diffusion ($b=32$) creates a sharp distributional shock that hinders gradient optimization. The authors formulate a curriculum that scales block size in integer powers of base $r=2$ over training step $s$:
$$
b(s)=\min\!\Big\{b_{\max},\;b_{0}\cdot r^{\,\left\lfloor\frac{\max(0,\,s-s_{0})}{\Delta}\right\rfloor}\Big\}
$$
Starting at $b_0=1$ for initial warmup steps $s \le s_0$, the block size doubles every $\Delta$ steps ($1 \to 2 \to 4 \to 8 \to 16 \to 32$) until reaching $b_{\max}=32$. This progressive schedule amortizes the structural gap by keeping early optimization closely aligned with the AR inductive bias, incrementally unlocking intra-block bidirectionality and parallel supervision. Simultaneously, the refinement steps per block $T(s) \propto 1/b(s)$ and the AR loss weight $\lambda$ can be smoothly annealed to transfer optimization capacity cleanly to full diffusion objectives.

### A Worked Example

Consider a sequence of length $L=8$ tokens $[w_1, \dots, w_8]$ partitioned into two blocks of size $b=4$: Block 1 ($w_1 \sim w_4$) and Block 2 ($w_5 \sim w_8$).

1. **Concatenation and Masking**: A corrupted sequence $x_t = [\tilde{w}_1, \dots, \tilde{w}_8]$ is concatenated with the ground-truth sequence $x = [w_1, \dots, w_8]$ to form $x_{\text{all}}$ of length 16.
2. **Attention Routing via $\mathbf{M}_{\text{all}}$**:
    - For positions 1-4 (Corrupted Block 1): $\mathbf{M}_{\text{BD}}$ allows all tokens $\tilde{w}_1 \sim \tilde{w}_4$ to attend bidirectionally to each other. $\mathbf{M}_{\text{OBC}}$ is empty since no prior block exists.
    - For positions 5-8 (Corrupted Block 2): $\mathbf{M}_{\text{BD}}$ enables bidirectional attention across $\tilde{w}_5 \sim \tilde{w}_8$. Crucially, $\mathbf{M}_{\text{OBC}}$ allows them to attend to the clean Block 1 ($w_1 \sim w_4$ at positions 9-12), while completely masking out clean Block 2 ($w_5 \sim w_8$ at positions 13-16).
    - For positions 9-16 (Clean Sequence): $\mathbf{M}_{\text{CC}}$ applies strict lower-triangular causal attention ($w_i$ sees only $w_{\le i}$), with zero visibility into corrupted positions 1-8.
3. **Dual Supervision in a Single Step**: The model runs one forward pass. Masked tokens in positions 1-8 calculate the denoising loss $\mathcal{L}_{\text{MDM}}$, while clean tokens in positions 9-16 calculate next-token predictions $\mathcal{L}_{\text{AR}}$. Gradients backpropagate concurrently.
4. **Inference Execution**: When decoding, previously generated blocks are locked into the KV cache. The current generation block denoises 32 tokens in parallel across discrete steps, providing high throughput while preserving historical causality.

### Loss & Training

The global training objective combines parallel block denoising and auxiliary causal supervision:
$$
\mathcal{L}_{\mathrm{total}}(\theta) = \mathcal{L}_{\mathrm{parallel}}(\theta) + \lambda \mathcal{L}_{\mathrm{AR}}(\theta)
$$
where parallel denoising across all blocks $\mathcal{B}$ supervises all tokens corrupted at step $t$ ($\mathcal{M}_t(i) = 0$):
$$
\mathcal{L}_{\mathrm{parallel}}(\theta) = \mathbb{E}\left[-\sum_{B\in\mathcal{B}}\sum_{i\in B:\,\mathcal{M}_{t}(i)=0}\log p_{\theta}\big(x_{i}\mid x_{t},x;\,\mathbf{M}_{\mathrm{all}}\big)\right]
$$
The hyperparameter $\lambda$ is set to $0.5$ to balance the effective token gradient contributions.

Key optimization details:
- **Optimization**: Adam optimizer with a learning rate of $1 \times 10^{-5}$ and global batch size of 1024 (effective batch of 8M tokens per iteration). Pretraining adaptation runs for 84,000 steps (24k constant, 60k cooldown) on 8K sequence length, consuming ~700B tokens to yield NBDiff-7B-Base.
- **Long Context Extension**: The model is further trained for 23,800 steps on $\ell = 32\text{k}$ sequences (~100B tokens) to unlock 32K context capabilities.
- **Instruction Tuning**: Fine-tuned on 10B tokens of 32K SFT reasoning data for 10 epochs (~17k steps), producing NBDiff-7B-Instruct.

## Key Experimental Results

### Main Results

NBDiff-7B-Instruct was evaluated against state-of-the-art open-source 7B-class instruction-tuned diffusion language models across general understanding (MMLU, MMLU-Pro, CMMLU, CEval, IFEval), mathematics (GSM8K, MATH), and code generation (MBPP, HumanEval).

| Benchmark | LLaDA-MoE (7B-A1B) | LLaDA2.0-mini (16BA1B prev) | Dream-v0-Instruct (7B) | SDAR (8B) | NBDiff-7B-Instruct (Ours) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MMLU** | 67.2 | 72.5 | 67.0 | 78.6 | **82.9** |
| **MMLU-Pro** | 44.6 | 49.2 | 43.3 | 56.9 | **71.9** |
| **CMMLU** | 64.3 | 67.5 | 58.8 | 75.7 | **79.8** |
| **CEval** | 63.9 | 66.5 | 58.0 | **72.7\*** | 72.5 |
| **IFEval** | 59.3 | 62.5 | **62.5** | 61.4 | 60.8 |
| **GSM8K** | 82.4 | 89.0 | 81.0 | **91.3** | 91.0 |
| **MATH** | 58.7 | 73.5 | 39.2 | 78.6 | **84.0** |
| **MBPP** | 70.0 | 77.8 | 58.8 | 72.0 | **87.6** |
| **HumanEval** | 61.6 | 80.5 | 55.5 | 78.7 | **89.0** |
| **Average (Avg)** | 61.1 | 71.0 | 58.2 | 74.0 | **79.9** |

*\* Note: Indicates non-official replication.*

### Ablation Study

Ablation studies demonstrate the contributions of attention mask choices, auxiliary AR loss, and gradual block growth across diverse base architectures (openPangu-7B, Qwen3-4B-Base, and Qwen3-8B-Base).

| Model & Configuration | GSM8K | MATH | HumanEval | MBPP | Average (Avg) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **openPangu-7B Adaptation Components** | | | | | |
| Annealed Attention Mask (DiffuLLaMA) | 70.05 | 35.46 | 26.83 | 45.00 | 44.34 |
| Plain Finetuning | 72.63 | 36.14 | 39.63 | 47.40 | 48.95 |
| + Auxiliary AR Loss | 75.13 | 43.30 | 40.24 | 53.20 | 52.97 (+4.02) |
| + AR Loss & Gradual Growth (Full Method) | **76.57** | **44.06** | **44.51** | **54.60** | **54.94** (+5.99) |
| **Architecture Generalization** | | | | | |
| Qwen3-4B: Annealed Mask | 76.57 | 28.66 | 25.61 | 59.40 | 47.56 |
| Qwen3-4B: Plain Finetuning | 72.18 | 24.84 | 31.10 | 56.80 | 46.23 |
| Qwen3-4B: Ours | **79.83** | **32.26** | **27.44** | **61.60** | **50.28** |
| Qwen3-8B: Annealed Mask | 80.67 | 25.76 | 39.02 | 49.80 | 48.81 |
| Qwen3-8B: Plain Finetuning | 78.32 | 24.22 | 42.68 | 58.20 | 50.85 |
| Qwen3-8B: Ours | **82.26** | **34.68** | **31.71** | **64.40** | **53.26** |
| **Attention Scheme Comparison (2000 steps)** | | | | | |
| Block-Causal (Bidirectional inside all past blocks) | 60.10 | 1.60 | 24.40 | 39.40 | 31.40 |
| Context-Causal (Ours: Strict causal past context) | **68.80** | **36.80** | **41.50** | **47.40** | **48.60** (+17.20) |

### Key Findings

- **Context-causal attention scores higher in a short adaptation run**: In Table 1’s 2,000-step comparison, the four-task mean rises from 31.4 to 48.6 and MATH from 1.6 to 36.8. The authors attribute this to better alignment with AR pretraining, but the comparison does not establish a unique mechanism.
- **The mean improves as components are added**: In the openPangu-7B comparison in Table 2, the mean rises from 48.95 to 52.97 and then to 54.94. The sequential ablation does not measure block growth alone or quantify gradient oscillation.
- **Base and SFT initialization have different strengths**: In Table 5, Qwen3-8B Base initialization leads on GSM8K, MATH, and MBPP. SFT initialization leads on HumanEval (42.68 vs. 31.71) and on the mean (54.39 vs. 53.26). The explanation about formatting priors is a hypothesis.

## Highlights & Insights

- **Continuous spectrum perspective**: Unifying autoregressive modeling and diffusion under a dynamic block-size continuum ($b=1 \to 32$) transforms a jarring architectural transition into a smooth curriculum optimization problem.
- **Reuse the clean branch of the same forward pass**: The auxiliary AR loss does not require a second forward pass, but the concatenated input contains two views. This does not imply zero compute overhead.
- **Single-run benchmark results**: NBDiff-7B-Instruct scores 84.0 on MATH and 89.0 on HumanEval, leading the baselines in Table 3. These are not multi-seed estimates or a guarantee for other long-horizon reasoning tasks.

## Limitations & Future Work

- **Adaptation still uses a substantial data budget**: The paper reports about 700B tokens at 8K and about 100B more at 32K, before instruction tuning. Cross-model scores do not control for pretraining resources or quantify savings over training from scratch.
- **Heuristic denoising step allocation**: Inference currently relies on fixed or semi-greedy denoising schedules per block, lacking dynamic early-exit mechanisms to adaptively allocate denoising steps based on block complexity.
- **Validation on ultra-large scales**: Experiments are conducted on models up to 8B parameters; evaluating stability and efficiency on 30B+ or mixture-of-experts (MoE) architectures remains an open direction.

## Related Work & Insights

- **vs DiffuLLaMA (Gong et al., 2025)**: DiffuLLaMA adapts AR models to full-sequence diffusion via random attention mask annealing, which causes severe training oscillations on long texts and requires processing whole sequences at inference. NBDiff targets Block-Diffusion with context-causal attention, maintaining stable training and enabling KV-cache reuse.
- **vs SDAR (Cheng et al., 2025)**: SDAR adopts a hybrid paradigm but relies on Block-Causal attention across past blocks and lacks structured parallel training. NBDiff demonstrates superior reasoning (+5.4 on MATH, +10.3 on HumanEval) by enforcing context causality and gradual block expansion.
- **vs LLaDA (Nie et al., 2025) & Dream-7B (Ye et al., 2025)**: These models train diffusion LLMs from scratch or operate on modest context windows (1K / 512). NBDiff proves that adapting existing AR models achieves superior 32K long-context modeling and reasoning while avoiding massive pretraining expenditures.

## Rating

- Novelty: ⭐⭐⭐⭐☆ (Ingenious formulation of AR-to-DLM adaptation as a block-size continuum with four-quadrant parallel masks)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Extensive ablations across multiple base model architectures and 9 major benchmarks, setting 7B DLM SOTA)
- Writing Quality: ⭐⭐⭐⭐⭐ (Clear mathematical formulation, cohesive narrative, and well-structured empirical validation)
- Value: ⭐⭐⭐⭐⭐ (Provides a highly practical, reproducible blueprint for accelerating LLM inference via diffusion adaptation)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Orthrus: Memory-Efficient Parallel Token Generation via Dual-View Diffusion](https://en.papernotes.org/NeurIPS2026/llm_efficiency/orthrus_memory-efficient_parallel_token_generation_via_dual-view_diffusion/)
- [\[NeurIPS 2026\] Multi-Token Residual Prediction](https://en.papernotes.org/NeurIPS2026/llm_efficiency/multi_token_residual_prediction/)
- [\[ICLR 2026\] Fast-dLLM v2: Efficient Block-Diffusion LLM](../../ICLR2026/llm_efficiency/fast-dllm_v2_efficient_block-diffusion_llm.md)
- [\[NeurIPS 2026\] SimSD: Simple Speculative Decoding in Diffusion Language Models](https://en.papernotes.org/NeurIPS2026/llm_efficiency/simsd_simple_speculative_decoding_in_diffusion_language_models/)
- [\[ICML 2026\] Sparser Block-Sparse Attention via Token Permutation](../../ICML2026/llm_efficiency/sparser_block-sparse_attention_via_token_permutation.md)

</div>

<!-- RELATED:END -->

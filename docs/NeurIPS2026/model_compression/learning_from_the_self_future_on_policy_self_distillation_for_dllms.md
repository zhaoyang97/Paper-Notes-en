---
title: >-
  [Paper Note] Learning from the Self-future: On-policy Self-distillation for dLLMs
description: >-
  [NeurIPS 2026][Model Compression][Diffusion LLM] Proposes d-OPSD, the first on-policy self-distillation framework tailored for dLLMs using suffix future conditioning and step-level divergence supervision, matching RLVR with ~10% optimization steps.
tags:
  - NeurIPS 2026
  - Model Compression
  - Diffusion LLM
  - On-Policy Distillation
  - Sample Efficiency
date: 2026-10-30
content_hash: c1cd824c3832e0c3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/learning_from_the_self_future_on_policy_self_distillation_for_dllms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/learning_from_the_self_future_on_policy_self_distillation_for_dllms/) for clean math rendering, diagrams, and cross-venue search.

# Learning from the Self-future: On-policy Self-distillation for dLLMs

**Conference**: NeurIPS 2026  
**arXiv**: [2606.18195](https://arxiv.org/abs/2606.18195)  
**Code**: [https://github.com/xingzhejun/d-OPSD](https://github.com/xingzhejun/d-OPSD)  
**Area**: Model Compression  
**Keywords**: diffusion language models, on-policy self-distillation, post-training, sample efficiency, reasoning  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/learning_from_the_self_future_on_policy_self_distillation_for_dllms/](https://en.papernotes.org/NeurIPS2026/model_compression/learning_from_the_self_future_on_policy_self_distillation_for_dllms/)  

## TL;DR
Tailored for the arbitrary-order non-autoregressive decoding of diffusion LLMs, d-OPSD introduces the first on-policy self-distillation framework by conditioning self-teachers on self-generated suffix future answers and providing step-level divergence supervision, achieving superior reasoning performance with only ~10% of RLVR optimization steps.

## Background & Motivation
On-policy distillation (OPD) has rapidly emerged as a highly promising paradigm for post-training large language models (LLMs). Compared to Reinforcement Learning with Verifiable Rewards (RLVR), which suffers from sparse terminal outcome signals and expensive rollout exploration, OPD leverages dense fine-grained supervision from a teacher distribution to guide the policy smoothly. Compared to traditional supervised fine-tuning (SFT), OPD draws training samples directly from the student's on-policy generations, effectively mitigating the exposure bias caused by train-test distribution mismatch. Extending this further, on-policy self-distillation (OPSD) utilizes a single model acting simultaneously as both teacher and student by providing privileged information to the teacher, achieving performance on par with or superior to RLVR with substantially higher sample efficiency on autoregressive (AR) models. However, existing AR-centric OPSD formulations are strictly bound to causal left-to-right decoding: privileged information (such as ground-truth reasoning traces) is concatenated as a prefix to the input prompt, and dense supervision is computed token by token via next-token prediction KL divergence.

Concurrently, diffusion large language models (dLLMs) model text generation as an iterative multi-step discrete denoising process, bypassing strict causal masking and unidirectional dependency to unlock arbitrary-order parallel generation and controllable infilling. While recent studies have attempted to apply RLVR (e.g., diffu-GRPO) to dLLMs, OPSD remains entirely unexplored in the diffusion setting. Directly porting AR-style OPSD to dLLMs leads to two fundamental structural misalignments. First, appending privileged information as a prompt prefix inherently stems from the autoregressive constraint where only causal suffix modeling $p(\text{suffix}|\text{prefix})$ is supported; for dLLMs equipped with bidirectional attention and non-causal infilling capabilities, forcing static external answers into the prompt destroys the truly on-policy nature of the student's exploration and restricts teacher conditioning. Second, dLLMs predict the categorical distributions over all masked token positions simultaneously at each denoising step and retain only the top-$k$ most confident tokens while remasking the rest; they do not factorize probabilities autoregressively into individual token conditionals, rendering standard token-level divergence incompatible with the Markov transitions of iterative denoising.

To bridge this gap, this paper argues that since dLLMs natively support arbitrary posterior condition modeling $p(\text{prefix}|\text{suffix})$, one can discard static prompt prefixes and directly utilize the student's self-generated complete solution as a suffix privileged condition for the self-teacher during denoising. **Core idea: construct d-OPSD, the first on-policy self-distillation framework tailored for dLLMs, which conditions the self-teacher on self-generated suffix future answers and enforces step-level divergence supervision across discrete denoising transitions, allowing the student to learn efficiently from its own "future experience."**

## Method

### Overall Architecture
d-OPSD employs a single shared underlying model $p_\theta$ serving simultaneously as both student and teacher, strictly matching the iterative discrete denoising dynamics of dLLMs. Given an input prompt $x$, the student model first samples a complete on-policy generation trajectory $Y = \{y_T, y_{T-1}, \dots, y_0\}$ across $T$ denoising steps, evolving from a fully masked sequence $y_T$ to a clean response $y_0$. At each denoising step $t \in (0, T]$, the student input is the noisy state $y_{\text{student}, t} = y_t$. Conversely, the self-teacher input $y_{\text{teacher}, t}$ is constructed by revealing a random subset of tokens from the student's self-generated final response $y_0$ at the currently masked positions with a fixed retaining ratio $\rho_{\text{teacher}}$, granting the teacher the privileged benefit of hindsight ("knowing the future outcome"). The model then computes step-level KL divergence over the core token transitions dictated by the teacher's most confident predictions, backpropagating gradients to guide the student towards high-quality denoising trajectories.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Prompt: x"] --> B["On-policy Trajectory Sampling<br/>Student samples full denoising trajectory Y and final answer y0"]
    B --> C["Suffix Future-Experience Teacher Construction<br/>Partially reveal y0 into current noisy state yt to build teacher input"]
    C --> D["Step-level Markov Divergence Supervision<br/>Enforce step-level KL divergence over teacher Top-k subset Kt"]
    D --> E["Pointwise Clipping & Batch Concatenation<br/>Concatenate trajectory states to prevent OOM & clip extreme logits"]
    E --> F["Updated dLLM Policy"]
```

### Key Designs

**1. Suffix Future-Experience Teacher Construction: Breaking the Static Prefix Constraint**

Standard AR-style OPSD relies on external human references or environmental reasoning chains prepended to the prompt as a prefix. This fails completely in tasks devoid of explicit chain-of-thought solutions (e.g., Countdown or Sudoku), and because the prefix comes from static offline datasets, it deviates from the true on-policy paradigm. d-OPSD leverages the inherent bidirectional capability of dLLMs to model $p(\text{prefix}|\text{suffix})$ by using the student's own generated sequence $y_0$. At each step $t$, the teacher input $y_{\text{teacher}, t}$ is formally defined as:

$$y_{\text{teacher}, t}^i = \begin{cases} y_0^i, & \text{if } i \in \mathcal{S}_t, \\ y_t^i, & \text{otherwise}, \end{cases}$$

where $\mathcal{S}_t$ is an index subset randomly selected with a fixed retaining ratio $\rho_{\text{teacher}}$ from the currently masked token positions. This design transports the teacher into a scenario akin to "knowing the eventual outcome in advance": observing parts of its own final answer, the model calibrates its intermediate token predictions. Empirical measurements show that while AR-style prefix conditioning results in an Overlap Top-20 vocabulary metric close to 1.0 (yielding virtually no new reasoning signals to the student), d-OPSD maintains a balanced Overlap Top-20 level around 0.6, transferring meaningful thinking patterns and fresh inductive biases to the student.

**2. Step-level Markov Divergence Supervision: Aligning with Discrete Denoising Transitions**

Autoregressive factorization reduces multi-step generation into independent single-token conditionals. In contrast, discrete diffusion models update state $y_t \to y_{t-1}$ by computing vocabulary distributions across all masked positions simultaneously, retaining only the top-$k$ most confident predictions while re-masking the remaining positions. Enforcing unweighted token-level supervision across all positions introduces severe noise from uncommitted positions. d-OPSD aligns dense supervision directly with the Markovian state transitions by computing KL divergence exclusively over the active subset $\mathcal{K}_t$:

$$\mathcal{L}_t = \frac{1}{|\mathcal{K}_t|} \sum_{i \in \mathcal{K}_t} \mathcal{D}_{\text{KL}}\left(\mathcal{P}_{\text{student}, t}^i \,||\, \mathcal{P}_{\text{teacher}, t}^i\right)$$

where $\mathcal{P}_t^i$ denotes the output vocabulary distribution at position $i$, and $\sum_{t=1}^T |\mathcal{K}_t| = L$. A critical insight is that the active subset $\mathcal{K}_t$ must be selected based on the teacher's distribution rather than the student's: prioritizing the teacher's most confident prediction positions compels the student to focus its optimization budget on the key reasoning decision boundaries identified by the privileged teacher.

**3. Trajectory Filtering, Pointwise Clipping, and Input Concatenation: Ensuring Training Stability and Efficiency**

The efficacy of on-policy self-distillation hinges on the quality of the student rollouts. d-OPSD incorporates a pass@k sampling mechanism (default $k=8$), repeatedly sampling trajectories per prompt until a verifiably correct final response $y_0$ is generated (or hitting the iteration limit), and computes the loss exclusively on correct trajectories. To prevent policy collapse and gradient explosion, the framework applies pointwise KL clipping with a threshold of 0.05 on vocabulary-level divergences and fixes the teacher policy during training to prevent co-adaptation drift. Crucially, because evaluating multi-step bidirectional attention across an entire trajectory would cause severe out-of-memory (OOM) errors if intermediate activation graphs were stored independently, d-OPSD concatenates all intermediate states across the $T$ steps along the batch dimension into a unified tensor of shape `(bsz * steps, seq_len)`. Since all inputs share the same parameters, gradients are accumulated in a single unified forward-backward pass without intermediate activation persistence.

### Loss & Training
The overall training objective of d-OPSD minimizes the expected step-level KL divergence over the entire $T$-step trajectory:

$$\mathcal{L}_{\text{OPSD}}(\theta) = \mathbb{E}_x \left[ \frac{1}{T} \sum_{t=1}^T \frac{1}{|\mathcal{K}_t|} \sum_{i \in \mathcal{K}_t} \mathcal{D}_{\text{KL}}\left( p_\theta(\cdot | y_{\text{student}, t}, x) \,||\, p_\theta(\cdot | y_{\text{teacher}, t}, x) \right) \right]$$

The optimization utilizes Reverse KL divergence for its mode-seeking property, preventing probability mass dispersion onto erroneous paths. The model is trained using LoRA ($r=128, \alpha=64$) on 4 NVIDIA GPUs with AdamW optimizer, learning rate $5 \times 10^{-6}$, and FlashAttention-2. The default retaining ratio $\rho_{\text{teacher}}$ is set to 0.25, and denoising steps are configured to half of the generation length using Block Diffusion (block length 32).

## Key Experimental Results

### Main Results
Experiments are conducted on the open-source diffusion base model LLaDA-8B-Instruct across four diverse benchmarks: mathematical reasoning (GSM8K, MATH500) and constraint planning (Countdown, 4x4 Sudoku). Baselines include the un-tuned base model, SFT variants, offline pseudo-trajectory distillation (d3LLM), and state-of-the-art RLVR approaches (diffu-GRPO, VRPO).

| Task / Evaluated Seq Len | LLaDA-8B (Base) | SFT Variant | d3LLM (Offline Distill) | diffu-GRPO (RLVR) | VRPO (RLVR) | d-OPSD (Ours) |
|---|---|---|---|---|---|---|
| **GSM8K (256)** | 76.0 | 78.8 | 72.7 | 79.8 | 80.1 | **81.0** (+1.2 vs GRPO) |
| **GSM8K (512)** | 79.5 | 81.1 | 76.4 | 81.9 | 81.5 | **82.2** (+0.3 vs GRPO) |
| **MATH500 (256)** | 31.8 | 32.6 | 30.6 | 37.2 | 35.6 | **37.2** (= GRPO) |
| **MATH500 (512)** | 36.2 | 34.8 | 37.0 | **39.2** | 34.8 | 37.8 (-1.4 vs GRPO) |
| **Countdown (128)** | 20.3 | 20.3 | 36.7 | 33.2 | 21.9 | **37.9** (+4.7 vs GRPO) |
| **Countdown (256)** | 19.1 | 14.5 | 12.5 | 31.3 | 21.1 | **32.3** (+1.0 vs GRPO) |
| **Sudoku (128)** | 11.5 | 16.5 | 9.1 | 18.4 | 12.8 | **23.9** (+5.5 vs GRPO) |
| **Sudoku (256)** | 6.9 | 8.5 | 6.6 | 12.9 | 9.6 | **20.6** (+7.7 vs GRPO) |

In terms of sample efficiency and convergence speed, d-OPSD demonstrates dramatic advantages:

| Optimization Steps to Convergence | GSM8K | MATH500 | Countdown | Sudoku | Average Ratio |
|---|---|---|---|---|---|
| **diffu-GRPO (RLVR)** | 7,700 steps | 6,600 steps | 5,000 steps | 3,800 steps | 100% baseline |
| **d-OPSD (Ours)** | **425 steps** | **100 steps** | **175 steps** | **425 steps** | **~5.4% optimization steps** |

### Ablation Study
Ablations on GSM8K (sequence length 256) evaluate the impact of various architectural and algorithmic components:

| Ablation Configuration / Mechanism | GSM8K Accuracy (%) | Analysis & Insight |
|---|---|---|
| **d-OPSD Full Model (Default)** | **81.0** | Suffix future + Reverse KL + Teacher $\mathcal{K}_t$ + Clip (0.05) + Fixed teacher |
| Retaining Ratio $\rho_{\text{teacher}} = 0.10$ | 80.5 | Weaker teacher guidance but still outperforms all baselines |
| Retaining Ratio $\rho_{\text{teacher}} = 0.50$ | 79.8 | Overly trivial teacher task harms distillation generalization |
| Active Subset from Student ($\mathcal{K}_t \leftarrow \text{Student}$) | 78.6 | -2.4% drop; student confidence is noisy and prone to error |
| Divergence Metric with Forward KL | 77.9 | -3.1% drop; mode-covering behavior causes diffuse, blurred predictions |
| Without Pointwise Clipping (No-clip) | 77.0 | Training destabilizes at ~step 150, collapsing to 69.37% by step 500 |
| Dynamic Unfixed Teacher Policy | 79.7 | Teacher drifts concurrently with student, losing stability |
| AR-style Prefix Conditioning | 78.4 | -2.6% drop; Top-20 vocabulary overlap is saturated near 1.0 |
| Single Rollout Sampling ($k=1$ without pass@k) | 80.4 | Still beats diffu-GRPO (79.8%) with minimal rollout compute |

### Key Findings
- **Order-of-Magnitude Sample Efficiency Gain**: Benefiting from dense step-level supervision provided by the self-teacher, d-OPSD converges in only 1.5% to 11.1% (average ~5.4%) of the gradient update steps needed by diffu-GRPO, greatly reducing post-training computational costs.
- **Suffix Conditioning Unlocks Superior Knowledge Transfer**: Contrasting with static prompt prefixes whose vocabulary distributions overlap almost completely with the student, suffix conditioning creates a balanced vocabulary overlap (~0.6), conveying richer and more diverse reasoning patterns.
- **Teacher-Driven Selection is Essential**: Conditioning the active step-level subset $\mathcal{K}_t$ on the teacher's top-$k$ confident tokens yields a 2.4% accuracy boost over student-selected positions, proving that the privileged teacher must guide which token transitions to commit to.

## Highlights & Insights
- **"Learning from the Self-Future" Transcends Causal Limits**: By exploiting the bidirectional attention of dLLMs, the model utilizes its own completed answers as posterior conditions, turning the intuitive human desire to "revisit the past knowing the outcome" into a rigorous mathematical formulation.
- **Step-level Markov Supervision Replaces Token-level Loss**: Properly identifying the fundamental operational difference between dLLMs and AR models, this work establishes step-level KL divergence as the foundational training objective for diffusion model distillation.
- **Batch Concatenation Resolves Memory Bottlenecks**: Flattening multi-step intermediate states into a single concatenated batch allows full-trajectory gradient backpropagation without persisting unrolled computation graphs, providing a clean recipe for dLLM training.

## Limitations & Future Work
- **Risk of Late-Stage Policy Collapse**: The authors openly document that similar to RLVR, d-OPSD in certain settings is susceptible to sudden policy degradation after reaching peak accuracy, likely caused by the aggressive mode-seeking behavior of reverse KL; integrating entropy regularization or momentum policy anchoring remains an important open challenge.
- **Reliance on Verifiable Answer Filters**: The current framework relies on pass@k verification to select correct trajectories for teacher construction. Extending self-future distillation to open-ended creative generation or summarization where external verifiers are absent requires unsupervised trajectory scoring mechanisms.

## Related Work & Insights
- **vs diffu-GRPO / VRPO**: These RLVR frameworks rely on scalar outcome rewards across thousands of exploration rollouts, suffering from high gradient variance and slow convergence; d-OPSD provides dense step-level distribution supervision, cutting optimization steps by ~95%.
- **vs d3LLM / CD4LM**: These prior diffusion distillation works focus on single-step or pseudo-trajectory distillation using static offline datasets, operating essentially as SFT variants prone to exposure bias; d-OPSD enforces full-trajectory on-policy sampling and dense step-level guidance.
- **vs Autoregressive OPSD (Self-Distilled Reasoner)**: AR OPSD is constrained to prepending reference solutions to input prompts under causal masking; d-OPSD is the first to exploit the bidirectional generation capability of dLLMs for suffix posterior conditioning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering framework that customizes on-policy self-distillation for diffusion LLMs using suffix future conditioning and step-level divergence.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Rigorous evaluation across math and planning tasks with insightful ablations on vocabulary overlap and failure modes, though evaluation on larger scale models remains future work.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical formulation, compelling narrative flow, and well-designed figures and appendices.
- Value: ⭐⭐⭐⭐⭐ Opens a highly sample-efficient and effective alternative to RLVR for dLLM post-training, setting a strong benchmark for the diffusion reasoning community.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Rethinking On-Policy Self-Distillation for Thinking Models](rethinking_on-policy_self-distillation_for_thinking_models.md)
- [\[NeurIPS 2026\] Training with Harnesses: On-Policy Harness Self-Distillation for Complex Reasoning](training_with_harnesses_on-policy_harness_self-distilla.md)
- [\[NeurIPS 2026\] KL for a KL: On-Policy Distillation with Control Variate Baseline](kl_for_a_kl_on_policy_distillation_with_control_variate_baseline.md)
- [\[NeurIPS 2026\] Cornerstones or Stumbling Blocks? Deciphering the Rock Tokens in On-Policy Distillation](cornerstones_or_stumbling_blocks_deciphering_the_rock_tokens_in_on_policy_distil.md)
- [\[NeurIPS 2026\] SEAD: Competence-Aware On-Policy Distillation via Entropy-Guided Supervision](sead_competence-aware_on-policy_distillation_via_entropy-guided_supervision.md)

</div>

<!-- RELATED:END -->

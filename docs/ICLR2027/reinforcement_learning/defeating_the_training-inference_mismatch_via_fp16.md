---
title: >-
  [Paper Note] Defeating the Training-Inference Mismatch via FP16
description: >-
  [ICLR 2027][Reinforcement Learning][Training-Inference Mismatch] Switching LLM RL fine-tuning from BF16 to FP16 eliminates numerical training-inference mismatch, closes the deployment gap, and outperforms complex importance-sampling patches across frameworks and model scales.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Training-Inference Mismatch
  - Mixed Precision
  - FP16
date: 2026-12-19
content_hash: e186dda46b7ac7ae
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/defeating_the_training-inference_mismatch_via_fp16/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/defeating_the_training-inference_mismatch_via_fp16/) for clean math rendering, diagrams, and cross-venue search.

# Defeating the Training-Inference Mismatch via FP16

**Conference**: ICLR 2027  
**arXiv**: [2510.26788](https://arxiv.org/abs/2510.26788)  
**OpenReview**: [https://openreview.net/forum?id=VCa6ExL3Zg](https://openreview.net/forum?id=VCa6ExL3Zg)  
**Code**: [https://github.com/sail-sg/Precision-RL](https://github.com/sail-sg/Precision-RL)  
**Area**: Reinforcement Learning  
**Keywords**: RL Fine-Tuning, Training-Inference Mismatch, Mixed Precision, FP16, BF16  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/defeating_the_training-inference_mismatch_via_fp16/](https://en.papernotes.org/ICLR2027/reinforcement_learning/defeating_the_training-inference_mismatch_via_fp16/)  

## TL;DR
This paper traces the instability of LLM reinforcement learning fine-tuning to the low mantissa precision of BF16, showing that simply switching both training and inference back to FP16 virtually eliminates the training-inference mismatch, closes the deployment gap, and boosts stability and accuracy across diverse RL algorithms, frameworks, and model scales.

## Background & Motivation
Reinforcement learning (RL) has become a standard post-training paradigm for sharpening the reasoning capabilities of large language models, yet RL fine-tuning remains notoriously fragile and prone to sudden training collapse. To maximize throughput, modern RL frameworks such as VeRL and Oat split computation across two distinct engines: a fast autoregressive inference engine (e.g., vLLM) for rollouts and a distributed training engine (e.g., PyTorch FSDP or DeepSpeed ZeRO) for gradient updates. Although both engines hold identical weights and should implement the same policy mathematically, differences in CUDA kernels, parallelization strategies, and autoregressive versus parallel execution cause their token probabilities to diverge numerically—a phenomenon known as the training-inference mismatch.

Existing remedies fall into two camps, neither of which resolves the problem cleanly. Algorithmic patches built on top of GRPO—such as token-level Truncated Importance Sampling (TIS) and sequence-level Masked Importance Sampling (MIS)—attempt to reweight the mismatched gradients. Token-level TIS remains biased and eventually collapses, whereas sequence-level MIS stabilizes training only at the cost of high variance and sluggish convergence. Worse still, both GRPO-based patches require an extra forward pass to evaluate the training engine's probabilities under the rollout weights (adding roughly 25% training overhead), and neither closes the deployment gap because parameters are still optimized for the training engine rather than the inference engine used at test time. Engineering workarounds fare no better: casting only the language-model head to FP32 fails to prevent collapse, hand-aligning kernels across engines is brittle and non-portable, and enforcing deterministic inference carries heavy latency penalties.

Rather than adding another algorithmic patch, this work steps back to examine the numerical substrate itself: floating-point precision. While BF16 became the default for LLM pretraining due to its FP32-like dynamic range, RL fine-tuning starts from a pretrained model whose weight and activation ranges are already well-behaved, making BF16's coarse 7-bit mantissa a liability that compounds rounding errors across long autoregressive rollouts. **Core idea: switch both training and inference in RL fine-tuning from BF16 to 10-bit-mantissa FP16—paired with standard dynamic loss scaling—to eliminate the training-inference mismatch at its root and close the deployment gap.**

## Method

### Overall Architecture
Instead of proposing a new RL objective or model architecture, the paper introduces a precision-level intervention together with a diagnostic evaluation protocol. Both the rollout engine and the trainer engine are switched uniformly from BF16 to FP16, relying on mature dynamic loss scaling already built into mainstream training stacks (PyTorch, Megatron, DeepSpeed) to guard against gradient underflow. By shrinking the numerical discrepancy between the inference policy $\mu(\cdot|\theta)$ and the training policy $\pi(\cdot|\theta)$, the optimization problem returns to a nearly on-policy regime where even vanilla importance-weighted policy gradient converges stably without extra forward passes or GRPO patches. To rigorously separate algorithmic flaws from task difficulty, the authors also construct a "sanity test" on a perfectible subset of MATH and validate the precision switch across two independent frameworks (VeRL and Oat) as well as MoE, LoRA, large dense, and Llama-based reasoning models.

### Key Designs

**1. Root-Cause Precision Diagnosis: Trading BF16's Dynamic Range for FP16's Mantissa Precision**

The training-inference mismatch damages RL optimization in two ways: sampling from $\mu(\cdot|\theta)$ while differentiating $\log \pi(y|x,\theta)$ yields a biased policy gradient, and optimizing parameters for $\pi$ leaves a deployment gap when the model is served via $\mu$. Comparing the two 16-bit formats clarifies why BF16 amplifies this gap: BF16 allocates 8 exponent bits and 7 mantissa bits (dynamic range $\approx 1.2 \times 10^{-38}$ to $3.4 \times 10^{38}$; next representable number above 1 is $1 + 2^{-7} \approx 1.007812$), whereas IEEE 754 FP16 allocates 5 exponent bits and 10 mantissa bits (dynamic range $\approx 6.1 \times 10^{-5}$ to $6.6 \times 10^{4}$; next representable number above 1 is $1 + 2^{-10} \approx 1.000977$).

Those 3 extra mantissa bits give FP16 $8\times$ finer numerical precision than BF16. During pretraining, wide dynamic range is essential to absorb volatile activations and gradients, which is why BF16 dominated. During RL fine-tuning, however, weights and activations already occupy a stable range, so BF16's exponent range is largely superfluous while its coarse rounding creates diverging token probabilities between training and inference kernels that compound exponentially over long reasoning traces. Offline measurements confirm that switching to FP16 tightly aligns token probabilities along the diagonal and cuts the sequence-level log-probability ratio mismatch by roughly $24\times$.

**2. Dynamic Loss Scaling for Stable FP16 Training and Unbiased Policy Gradients**

Historically, FP16 fell out of favor because its narrow 5-bit exponent risked gradient underflow and required cross-worker overflow synchronization. Modern frameworks have long solved this with dynamic loss scaling: the loss is multiplied by a scaling factor $S$ prior to backpropagation to lift small gradients into FP16's representable range, divided back by $S$ before the optimizer step, and $S$ is automatically increased after overflow-free intervals or reduced immediately upon detecting infinities. Because this machinery is already standard in PyTorch, DeepSpeed, and Megatron, enabling FP16 in RL frameworks requires only a few lines of configuration and incurs no inference slowdown.

Eliminating the precision mismatch also transforms the algorithmic landscape. Under BF16, extreme sequence-level importance ratios $\pi(y|x,\theta)/\mu(y|x,\theta')$ cause severe variance, forcing practitioners to layer TIS or MIS patches onto GRPO. Under FP16, the importance ratios concentrate tightly around unity, allowing the classic unbiased importance-weighted policy gradient estimator to train stably out of the box—saving the ~25% extra forward-pass cost of GRPO patches while simultaneously removing the deployment gap.

**3. A Sanity Test for RL Algorithms on a Perfectible Dataset**

Standard reasoning benchmarks mix trivial prompts that waste compute with unsolvable prompts that mask whether poor accuracy stems from a flawed RL algorithm or an inherent model ceiling. To isolate algorithmic reliability cleanly, the authors build a perfectible dataset by sampling 40 responses per MATH problem using DeepSeek-R1-Distill-Qwen-1.5B and retaining only problems whose initial accuracy falls between 20% and 80%, yielding 1,460 solvable yet non-trivial questions.

Because every problem in this dataset is already within the base model's latent capability, a sound RL algorithm should theoretically drive training accuracy toward 100%; the authors set convergence above 95% training accuracy as the pass threshold. This compact diagnostic makes it inexpensive to expose early collapse, convergence-speed bottlenecks, and deployment gaps on held-out benchmarks like AIME 2024.

### Loss & Training
With the mismatch suppressed under FP16, the paper evaluates the clean importance-weighted policy gradient estimator (PG-IS):

$$\nabla_{\theta}\mathcal{J}_{\text{pg-is}}(x)=\mathbb{E}_{y\sim\mu(\cdot|x,\theta^{\prime})}\left[\frac{\pi(y|x,\theta)}{\mu(y|x,\theta^{\prime})}\nabla_{\theta}\log\pi(y|x,\theta)\cdot A(x,y)\right]$$

where $A(x,y)=R(x,y)-B(x)$ uses a group-average baseline as in GRPO and RLOO. By contrast, GRPO-Token-TIS and GRPO-Seq-MIS wrap the Dr.GRPO clipped objective with an auxiliary ratio $\pi(\cdot|\theta')/\mu(\cdot|\theta')$, incurring an extra forward pass (~25% overhead assuming backward costs $2\times$ forward). Sanity-test runs use 8 NVIDIA A100 80G GPUs, context length 8,000, batch size 64 prompts (8 rollouts each), 4 gradient steps per policy iteration, `clip_higher=0.28`, and IS clip threshold $C=3$. Larger-scale MoE (`Qwen3-30B-A3B-Base`) and dense (`Qwen3-14B-Base`) experiments run on 8 nodes (64 GPUs) with VeRL + vLLM 0.10.0, max response length 20,480, and learning rate $1\times 10^{-6}$.

## Key Experimental Results

### Main Results
The table below summarizes the sanity-test results on the 1,460-question perfectible MATH dataset using DeepSeek-R1-Distill-Qwen-1.5B across VeRL and Oat, alongside AIME 2024 evaluation:

| Method | Precision | VeRL Peak Train Acc | Oat Peak Train Acc | AIME 2024 | Training Behavior |
|--------|-----------|---------------------|--------------------|-----------|-------------------|
| Vanilla GRPO (Dr.GRPO) | BF16 | 73% | 84% | Degrades at collapse | Collapses early |
| GRPO + Token-TIS | BF16 | 82% | 88% | Degrades at collapse | Prolongs slightly, still collapses |
| GSPO | BF16 | Higher than Token-TIS | Higher than Token-TIS | Better than Token-TIS | Grad norm hits NaN at 1,200 steps in VeRL |
| GRPO + Seq-MIS | BF16 | 95% | 95% | 34% | Only stable BF16 baseline; slow, deployment gap |
| **PG-IS (Vanilla Unbiased PG)** | **FP16** | **99%** | **99%** | **39%** | **Fully stable, fastest convergence, no extra forward pass** |

To verify that FP16 does not merely improve standalone inference quality, the authors evaluate the initial DeepSeek-R1-Distill-Qwen-1.5B checkpoint offline (32 samples/question, temperature 0.6, top-$p$ 0.95) across precisions and token budgets:

| Inference Dtype | AMC23 (8K) | AIME24 (8K) | AMC23 (32K) | AIME24 (32K) |
|-----------------|------------|-------------|-------------|--------------|
| BF16 | 50.38 | 22.60 | 62.35 | 29.90 |
| FP16 | 50.60 | 20.10 | 63.10 | 30.94 |
| FP32 | 51.54 | 22.30 | 62.42 | 28.44 |

### Ablation Study
Precision combinations are ablated on VeRL (vLLM inference + PyTorch FSDP training), followed by generalization checks across model architectures and training regimes:

| Config / Regime | Experimental Setup | Key Outcome |
|-----------------|--------------------|-------------|
| Train BF16 + Infer BF16 | Standard framework default | Large mismatch; early training collapse |
| Train BF16 + Infer FP16 | Higher precision on inference only | Better stability and reward than BF16/BF16, still trails FP16/FP16 |
| Train BF16 + Infer FP32 | FP32 inference engine | Fully stable with no collapse, but nearly $3\times$ slower inference |
| **Train FP16 + Infer FP16** | **Recommended configuration** | **Lowest mismatch, near-100% train acc, zero speed penalty** |
| MoE RL (`Qwen3-30B-A3B-Base`) | DAPO-Math-17k, 3 RL algorithms | Consistent stability and validation gains across Seq-MIS, Token-TIS, PG-Seq-TIS |
| LoRA RL (`Qwen2.5-Math-1.5B`) | MATH, rank=32, $\alpha$=64, lr=$4\times 10^{-5}$ | BF16 collapses around step 600; FP16 stays stable throughout |
| Large Dense RL (`Qwen3-14B-Base`) | 54.4k curated math prompts, DAPO | Faster reward growth and higher AIME 2024 accuracy under FP16 |
| Other Family (`OctoThinker-3B`) | Llama3.2-3B mid-trained base, GRPO | BF16 destabilizes around step 150; FP16 trains smoothly |

### Key Findings
- **Higher inference precision alone is not the driver**: Offline scores on AMC23 and AIME24 are virtually identical across BF16, FP16, and FP32, proving that FP16's RL gains come from shrinking the training-inference mismatch (~24x lower sequence-level divergence) rather than better standalone decoding.
- **Algorithmic differences largely vanish under FP16**: When GRPO, GSPO, Token-TIS, Seq-MIS, and vanilla PG-IS are all run in FP16, their training and evaluation curves become nearly indistinguishable because the reduced mismatch turns optimization into a near on-policy problem.
- **Growing mismatch predicts collapse**: Every collapsing BF16 run exhibits an expanding mismatch beforehand, with same-weight policy differences $\pi(\cdot|\theta')-\mu(\cdot|\theta')$ approaching extreme values near $\pm 1$. Framework backends also matter slightly: DeepSpeed ZeRO (Oat) starts with a smaller initial mismatch than PyTorch FSDP (VeRL).
- **Resolving the BF16 bias-variance trade-off**: Under BF16, low-variance/high-bias methods (GRPO, Token-TIS, GSPO) climb quickly then collapse, while low-bias/high-variance methods (Seq-MIS) survive but converge slowly and hit a lower ceiling; FP16 reduces both mismatch bias and importance-sampling variance simultaneously.

## Highlights & Insights
- **First-principles root-cause fix**: Instead of stacking increasingly complex off-policy corrections onto GRPO, the authors trace instability directly to IEEE 754 mantissa precision. A few-line precision change simultaneously eliminates ~25% forward-pass overhead and closes the deployment gap.
- **Clean experimental discipline**: Combining an offline control (ruling out inference-only gains), a falsifiable 1,460-problem sanity test, two independent RL codebases (VeRL and Oat), and broad generalization checks (MoE, LoRA, 14B dense, Llama family) makes the empirical case unusually convincing.
- **Broad transferability across post-training workloads**: The same precision insight applies directly to multimodal VLM RL, long-horizon agentic RL, and MoE routing-sensitive post-training—any setup coupling autoregressive rollout engines with distributed trainers should audit BF16 rounding before adding heavier KL penalties or algorithmic patches.

## Limitations & Future Work
- **Overflow risk at extreme scale**: As the authors note, FP16's 5-bit exponent may introduce overflow management challenges for ultra-large models (e.g., 100B+ parameters) or outlier-heavy architectures, even though recent large-scale FP8 training suggests such issues are engineering-solvable.
- **Curve-heavy reporting and narrow task domain**: Many generalization results (MoE, LoRA, 14B dense, OctoThinker, and precision ablations) are presented primarily as reward/accuracy plots rather than full numerical tables, and all evaluations focus on math reasoning; verification on code generation, general RLHF, and multi-turn tool-use tasks remains open.
- **Interaction with FP8 rollouts**: Production RL systems increasingly adopt FP8 inference for throughput, leaving an important open question on how to balance FP8 speed against FP16-level training-inference consistency.
- **Minor naming inconsistency in source**: Section 5.3 and Table 3 specify `Qwen3-14B-Base` for the large dense experiment, whereas Appendix A.2 prose once mentions `Qwen2.5-14B-Base` (⚠️ refer to the original paper).

## Related Work & Insights
- **vs Token-level TIS (Yao et al., 2025)**: They patch GRPO with token-level truncated importance ratios to counter off-policy drift, whereas this work removes the numerical mismatch at its source; Token-TIS still collapses from gradient bias and incurs ~25% extra forward compute.
- **vs Sequence-level MIS (Liu et al., 2025a)**: They stabilize BF16 training via unbiased sequence-level masked importance sampling, but suffer from high variance, slow convergence, and a deployment gap (34% vs. 39% on AIME 2024); FP16 achieves faster convergence and a higher ceiling with simpler policy gradients.
- **vs Engineering Alignment & Deterministic Inference (Team et al., 2025a; He, 2025)**: Hand-aligning kernels across engines is brittle and non-portable, while deterministic inference degrades throughput without directly bridging trainer-inference differences; switching to FP16 leverages native framework support for a universal drop-in fix.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Breaks out of the algorithmic-patch mindset by identifying BF16's mantissa precision as the neglected root cause of RL training-inference mismatch.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Validated across two frameworks, five algorithms, MoE, LoRA, 14B dense, and Llama-derived models, though limited to math tasks and light on exact summary tables for larger runs.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, well-structured narrative moving smoothly from floating-point fundamentals to offline diagnostics and large-scale RL validation.
- Value: ⭐⭐⭐⭐⭐ A near-zero-cost configuration change that immediately solves a major pain point in modern LLM RL post-training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Rethinking GFlowNet Training: Negative Reinforce Dynamics](rethinking_gflownet_training_negative_reinforce_dynamics.md)
- [\[ICML 2026\] Safe Reinforcement Learning with Preference-Based Constraint Inference](../../ICML2026/reinforcement_learning/safe_reinforcement_learning_with_preference-based_constraint_inference.md)
- [\[ICLR 2026\] Optimistic Task Inference for Behavior Foundation Models](../../ICLR2026/reinforcement_learning/optimistic_task_inference_behavior_models.md)
- [\[ICLR 2026\] Learning Human Habits with Rule-Guided Active Inference](../../ICLR2026/reinforcement_learning/learning_human_habits_with_rule-guided_active_inference.md)
- [\[NeurIPS 2025\] ALINE: Joint Amortization for Bayesian Inference and Active Data Acquisition](../../NeurIPS2025/reinforcement_learning/aline_joint_amortization_for_bayesian_inference_and_active_data_acquisition.md)

</div>

<!-- RELATED:END -->

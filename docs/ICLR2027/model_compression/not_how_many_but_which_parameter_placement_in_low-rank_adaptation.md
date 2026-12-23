---
title: >-
  [Paper Note] Not How Many, But Which: Parameter Placement in Low-Rank Adaptation
description: >-
  [ICLR 2027][Model Compression][LoRA Parameter Placement] Shows that while random sparse LoRA subsets work under SFT, GRPO on base models fails unless fewer than 0.05% of B-matrix entries are selected via 50-pass initialization gradient or diagonal Fisher scoring.
tags:
  - ICLR 2027
  - Model Compression
  - Parameter-Efficient Fine-Tuning
  - LoRA
  - GRPO
date: 2026-12-19
content_hash: 47c4cb45289318fb
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/not_how_many_but_which_parameter_placement_in_low-rank_adaptation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/not_how_many_but_which_parameter_placement_in_low-rank_adaptation/) for clean math rendering, diagrams, and cross-venue search.

# Not How Many, But Which: Parameter Placement in Low-Rank Adaptation

**Conference**: ICLR 2027  
**arXiv**: [2605.12207](https://arxiv.org/abs/2605.12207)  
**OpenReview**: [https://openreview.net/forum?id=v9o0A0YbXt](https://openreview.net/forum?id=v9o0A0YbXt)  
**Area**: Model Compression  
**Keywords**: Parameter-Efficient Fine-Tuning, Sparse LoRA, Parameter Placement, GRPO Reinforcement Learning, Gradient Structure  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/not_how_many_but_which_parameter_placement_in_low-rank_adaptation/](https://en.papernotes.org/ICLR2027/model_compression/not_how_many_but_which_parameter_placement_in_low-rank_adaptation/)  

## TL;DR
This paper demonstrates a sharp regime split for ultra-sparse LoRA: under GRPO on base models, random parameter placement completely fails, whereas selecting fewer than 0.05% of $\mathbf{B}$-matrix entries via 50 initialization forward-backward passes (gradient magnitude or diagonal Fisher) recovers full LoRA accuracy in under 10 seconds.

## Background & Motivation
Low-Rank Adaptation (LoRA) has become the standard approach to parameter-efficient fine-tuning (PEFT) of large language models, and follow-up methods such as VeRA, FourierFT, and LoRA-XS push trainable parameter counts even lower—recent work even reports successful RL reasoning adaptation on instruction-tuned models with roughly a dozen parameters via random low-dimensional projections. Yet this line of work rests on an untested assumption: that adaptation quality is governed primarily by *how many* parameters are trained, rather than *which* ones. While prior studies under supervised fine-tuning (SFT) showed that small random subsets can recover substantial performance, it remained unclear whether this insensitivity to parameter identity is universal or merely an artifact of supervised optimization.

When moving from SFT to GRPO reinforcement learning on base models, the authors uncover a stark divergence. Under SFT, random and informed subsets perform similarly; under GRPO on base models, random placement stays flat at base-model accuracy regardless of budget or scaling factor. The underlying tension lies in the geometry of the gradients: SFT gradients are low-rank and directionally aligned across steps, allowing almost any subset to accumulate coherent updates along the dominant direction, whereas GRPO gradients are high-rank and near-orthogonal across steps, causing most coordinates to random-walk and cancel out so that only a sparse set of directionally consistent entries retains learning signal.

To isolate parameter identity from parameter count, the paper formalizes the parameter placement problem in LoRA and exploits the clean starting point $\mathbf{B}=\mathbf{0}$, where the initial model matches the pretrained network exactly. **Core idea: freeze $\mathbf{A}$, allocate the entire sparse budget $k$ to $\mathbf{B}$, and run 50 supervised forward-backward passes at initialization to score entries by mean gradient magnitude $\hat{S}$ or diagonal Fisher $\hat{F}$, locking in a global top-$k$ "circuit" concentrated at the residual-stream interface that recovers or exceeds full LoRA under noisy GRPO.**

## Method

### Overall Architecture
Starting from a pretrained model with LoRA adapters $\{\mathbf{B}^{(\ell)}, \mathbf{A}^{(\ell)}\}$ on all linear layers, the method freezes every randomly initialized $\mathbf{A}^{(\ell)}$ and sets $\mathbf{B}^{(\ell)}=\mathbf{0}$, dedicating the entire global budget of $k$ trainable parameters to $\mathbf{B}$. A lightweight circuit-discovery phase then executes $N=50$ supervised cross-entropy forward-backward passes on the training distribution to accumulate element-wise gradient statistics. Finally, the global top-$k$ entries across all layers form binary masks enforced via gradient hooks during downstream SFT or GRPO training, paired with $\alpha$-scaling to compensate for the reduced effective adapter norm.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pretrained Model + All-Linear LoRA<br/>Frozen Random A, B = 0"] --> B["Frozen A & B-Only Budget Allocation<br/>Assign All k Params to B"]
    B --> C["Initialization Circuit Discovery<br/>N=50 Supervised Forward-Backward Passes<br/>Compute Gradient Magnitude Ŝ or Diagonal Fisher F̂"]
    C --> D["Global Top-k Sparse Mask Training<br/>Gradient Hook m ⊙ ∇B + α Scaling"]
    D -->|SFT or GRPO| E["Inference & Deployment<br/>k Non-Zero B Entries Merged into Base"]
```

### Key Designs

**1. Frozen A & B-Only Budget Allocation: eliminating zero-gradient waste at initialization**

If a fixed sparse budget $k$ is split between $\mathbf{A}$ and $\mathbf{B}$, initialization at $\mathbf{B}=\mathbf{0}$ implies $\mathbf{B}\mathbf{A}\mathbf{x}=\mathbf{0}$ for any $\mathbf{A}$, so $\nabla_{\mathbf{A}}\mathcal{L}=\mathbf{0}$. Every parameter slot assigned to $\mathbf{A}$ sits idle at the start of training and remains suppressed by the small norm $\|\mathbf{B}\|$ even after updates begin, wasting scarce capacity under extreme sparsity.

Following the fixed-projection principle, the method freezes $\mathbf{A}$ permanently and assigns all $k$ trainable entries to $\mathbf{B}$. Formally, it selects per-layer binary masks $\mathbf{m}^{(\ell)} \in \{0,1\}^{h_\ell \times r_\ell}$ subject to $\sum_\ell \|\mathbf{m}^{(\ell)}\|_0 = k$ and trains only $\{\mathbf{m}^{(\ell)} \odot \mathbf{B}^{(\ell)}\}$. Empirically, $\mathbf{B}$-only training dominates joint $\mathbf{A}+\mathbf{B}$ training at every matched budget—for instance, on Qwen2.5-1.5B GSM8K at $k=1{,}600$, $\mathbf{B}$-only reaches 61.2% versus 9.3% for $\mathbf{A}+\mathbf{B}$.

**2. Initialization Circuit Discovery: identifying high-signal entries in 50 gradient passes**

Because $\mathbf{B}=\mathbf{0}$ at initialization leaves model predictions identical to the pretrained backbone, the initial per-example gradients $g_{k,ij} = [\nabla_{\mathbf{B}}\mathcal{L}(x_k)]_{ij}$ directly measure each entry's utility for reducing loss. The paper defines two element-wise scoring functions over $N$ examples:

$$\hat{S}_{ij} = \left|\frac{1}{N}\sum_{k=1}^{N} g_{k,ij}\right|, \qquad \hat{F}_{ij} = \frac{1}{N}\sum_{k=1}^{N} g_{k,ij}^2$$

The gradient magnitude score $\hat{S}_{ij}$ estimates $|\mathbb{E}[g_{ij}]|$, isolating entries whose gradients maintain a consistent sign across examples, while the diagonal Fisher score $\hat{F}_{ij}$ estimates $\mathbb{E}[g_{ij}^2] = \mu_{ij}^2 + \sigma_{ij}^2$, capturing both mean drift and sensitivity. Because scores are strongly heavy-tailed—top entries sit $100\text{--}1000\times$ above the median—$N=50$ passes already achieve 97%–99% top-10K overlap with an $N=100$ reference circuit. Crucially, discovery always uses standard supervised cross-entropy loss even when downstream training is GRPO, requires no optimizer state, finishes in 8.5s on a single GPU for a 7B model (<0.5% of SFT and <0.2% of GRPO FLOPs), and yields a compact (<40 KB for 10K entries) reusable mask.

**3. Global Top-k Sparse Mask Training: explaining the regime split and routing capacity across layers**

Rather than enforcing uniform per-layer budgets, the method selects the global top-$k$ entries across all linear layers and applies a binary gradient hook $\nabla \mapsto \nabla \odot \mathbf{m}$ (setting `requires_grad=False` on layers with zero selected entries). To offset the smaller effective adapter norm induced by extreme sparsity, sparse runs scale the LoRA factor to $\alpha = 32 \times r$ (e.g., $\alpha=1024$ for $r=32$, compared to $\alpha=32$ for full LoRA).

The authors explain why this matters specifically under RL via single-step signal retention $\rho(\mathbf{m}, g) = \|\mathbf{m}\odot g\|^2 / \|g\|^2$ and multi-step accumulation. Although top-0.05% entries capture 8%–15% of per-step gradient energy ($160\text{--}300\times$ random), single-step retention alone does not explain why random works for SFT. Under SFT, gradients have effective rank 2.0–5.8, step-to-step cosine similarity 0.61–0.85, and accumulation efficiency 81%–93%, so arbitrary subsets still project onto the coherent direction. Under GRPO, effective rank jumps to 7.7–21.8, step cosine similarity drops to $-0.03\text{--}0.04$, and accumulation efficiency falls to 18%–28%, so random coordinates random-walk while informed circuits move $1.4\text{--}2.1\times$ more in cumulative update energy. Global selection also concentrates 70%–98% of budget into early layers (0–4) and residual-stream interface projections (V, O, Down)—and in VLMs automatically routes 73%–99% of budget to the vision encoder bottleneck.

### Loss & Training
- **Circuit discovery**: $N=50$ supervised cross-entropy forward-backward passes in bfloat16, batch size 1, max length 1024 on the target training set; accumulated float32 gradients sit on CPU (178 MB for 7B).
- **GRPO training**: Qwen2.5 base models train for 2,000 steps with DAPO (1.5B/3B GSM8K) or DR-GRPO (3B MATH, 7B), $\beta=0$, lr $1\times 10^{-6}$, 4 generations per prompt, and binary correctness rewards graded symbolically via `math_verify`; Llama instruct models use 4-bit Unsloth with BNPO loss ($\beta=0.002$).
- **SFT training**: TRL `SFTTrainer` on Alpaca, Bespoke-Stratos, or MathV360K with rank 32, default lr $2\times 10^{-4}$ ($5\times 10^{-5}$ for 7B/8B), and 1,000 steps; all main evaluations use greedy decoding (temperature 0.0), while OOD pass@k uses $n=64$ at temperature 0.7.

## Key Experimental Results

### Main Results

The table below summarizes GRPO accuracy (%) on GSM8K and MATH-500 under greedy decoding (`★` denotes $k=10\text{K}$; all others use $k=50\text{K}$, under 0.1% of LoRA parameters):

| Model | Task | Pretrained | Random | $\hat{S}$ (Ours) | $\hat{F}$ (Ours) | Full LoRA |
|-------|------|------------|--------|------------------|------------------|-----------|
| Qwen2.5-1.5B★ | GSM8K | 9.5 | 9.8 | **64.2** | 63.2 | 62.8 |
| Qwen2.5-3B★ | GSM8K | 62.1 | 62.3 | 70.6 | **73.6** | 71.9 |
| Qwen2.5-7B | GSM8K | 79.3 | 79.6 | 85.2 | 86.3 | **87.6** |
| Llama-3.2-3B-Inst | GSM8K | 70.4 | 67.9 | 73.9 | 72.6 | **74.7** |
| Llama-3.1-8B-Inst | GSM8K | 82.9 | 83.4 | 86.2 | 85.9 | **86.4** |
| Qwen2.5-1.5B★ | MATH-500 | 17.4 | 18.8 | **43.6** | 42.2 | 41.4 |
| Qwen2.5-3B | MATH-500 | 50.6 | 51.0 | 60.4 | **63.2** | 62.6 |
| Qwen2.5-7B | MATH-500 | 53.6 | 55.2 | 74.8 | **76.0** | 74.6 |
| Llama-3.2-3B-Inst | MATH-500 | 43.6 | 50.2 | 50.8 | **51.0** | 50.8 |
| Llama-3.1-8B-Inst | MATH-500 | 50.4 | 53.2 | 54.6 | 55.8 | **56.6** |

Under SFT on Alpaca (7-benchmark, 5-seed average), gains over random are modest (e.g., Qwen2.5-7B at $k=100\text{K}$: Random 71.1%, $\hat{S}$ 71.4%, $\hat{F}$ 71.5%, Full LoRA 71.5%). On multimodal MathVista (Qwen2.5-VL-7B, $k=10\text{K}$), $\hat{S}$ reaches 67.8%, slightly edging Full LoRA (66.9%). On harder reasoning SFT (Bespoke-Stratos → GPQA Diamond at $k=5\text{K}$), $\hat{S}$ (43.3%) outperforms Random (41.1%) and $\hat{F}$ (31.1%), though it still trails Full LoRA (50.7%).

### Ablation Study

The table below compares scoring functions (element-level vs. row-level) and budget scaling under GRPO on Qwen2.5-1.5B GSM8K (Base = 9.5%) plus the extreme-sparsity 3B MATH-500 result:

| Config / Scoring Method | Regime | Budget $k$ | Accuracy (%) | Note |
|-------------------------|--------|------------|--------------|------|
| Full LoRA | GRPO | Full (~20.6M) | 62.8 | 1.5B GSM8K reference |
| Random | GRPO | 1K / 5K / 10K | 9.5 / 9.8 / 9.5 | Fails across all budgets and $\alpha$ up to 4,096 (9.3–9.8%) |
| $\hat{S}$ (element-level grad mag) | GRPO | 1K / 5K / 10K | 43.2 / 62.2 / **64.2** | Scales smoothly; surpasses Full LoRA at 10K |
| $\hat{F}$ (element-level diag Fisher) | GRPO | 1K / 5K / 10K | 47.5 / 62.8 / 63.2 | Leads $\hat{S}$ at 1K; matches Full LoRA at 10K |
| Weight Magnitude (element-level) | GRPO | 10K | 34.2 | Weight-only heuristic collapses under GRPO |
| Wanda (element-level) | GRPO | 10K | 44.8 | Weight-times-gradient recovers only partial gain |
| Row Fisher / Row Mag / Row Wanda | GRPO | ~10K (row-level) | 41.6 / 33.1 / 43.2 | Coarse row selection lags element-level circuits |
| $\hat{F}$ (Qwen2.5-3B, MATH-500) | GRPO | 1K (0.002%) | **62.4** | Matches Full LoRA (62.6%) with just 1,000 parameters |

### Key Findings
- **Gradient geometry explains when placement matters**: On MATH across Qwen2.5-1.5B/3B/7B (Table 1), SFT gradients exhibit low effective rank (2.0–5.8), high step-wise cosine similarity (0.61–0.85), and high accumulation efficiency (0.81–0.93), whereas GRPO gradients are high-rank (7.7–21.8), near-orthogonal ($-0.03$ to $0.04$), and retain only 0.18–0.28 of their energy. A controlled 2-layer MLP experiment confirms that dense targets are insensitive to placement while sparse noisy targets require informed selection.
- **Early-layer and residual-stream concentration with a Readers vs. Writers split**: Top-10K circuits place 70%–98% of budget in layers 0–4. Although Gate and Up hold 76.8% of $\mathbf{B}$ parameters, they are consistently underrepresented, while V (0.9% of parameters) captures 21.3%–39.2% and O captures 38.2%–59.9% at 7B. Sign-consistency and SVD analyses show a two-factor rule: high sign consistency is necessary (Gate/Up also have it) but insufficient; selected modules sit at the residual-stream interface as either *attention readers* (V, K: high left singular vector alignment) or *residual writers* (O, Down: high spectral concentration), a dissociation replicated on Llama-3.2-3B.
- **Stronger OOD generalization via implicit regularization**: Circuits discovered across GSM8K, MATH, and NuminaMath share 21%–30% of elements (hundreds of times above chance). On Qwen2.5-3B, MATH-trained $\hat{F}$ (50K) matches or exceeds Full LoRA on GSM8K transfer (74.4% vs. 73.8%) and AMC 2023 (35.0% vs. 32.5% pass@1; 100% pass@64). On GSM8K→MATH-500, Full LoRA degrades catastrophically to 34.2% ($-14.8\text{pp}$ below base), whereas $\hat{S}$ (10K) improves to 53.8%.
- **Causal knockout and logit-lens dynamics**: Zeroing $\hat{F}$-ranked entries in a trained Full LoRA degrades accuracy faster than random knockout in all four configurations (up to $-12.2\text{pp}$ peak gap on 7B MATH), causally validating that scored entries carry the adapter's function. Logit-lens trajectories further show that early-layer circuit updates compound into large output-distribution shifts in deeper layers, while random circuits produce near-zero behavioral divergence despite comparable effective weight norm.

## Highlights & Insights
- **Unifying SFT insensitivity and RL failure under gradient geometry**: Rather than presenting another pruning heuristic, the paper explains *why* random ultra-sparse adapters work in SFT yet collapse in base-model GRPO using effective rank, step cosine similarity, accumulation efficiency, and synthetic SNR validation. This resolves an apparent contradiction with prior minimal-parameter elicitation work.
- **Zero-rollout circuit discovery transfers from supervised loss to GRPO**: Discovering GRPO circuits requires no RL rollouts—50 supervised cross-entropy passes finish in under 10 seconds and predict which coordinates will accumulate displacement during policy optimization. The trick works because the scores capture intrinsic structural sensitivity at the backbone's residual-stream interface rather than trajectory-specific RL noise.
- **Automatic bottleneck localization in multimodal architectures**: On Qwen2.5-VL-7B for MathVista, global top-$k$ scoring automatically allocates 73% ($\hat{S}$) to 99% ($\hat{F}$) of budget to the vision encoder, whereas random placement dumps 84% into the already math-capable LLM. Practitioners can reuse this 10-second diagnostic to decide which subsystem to adapt in any modular or multimodal architecture.

## Limitations & Future Work
- **Narrow RL task scope**: As the authors note, GRPO experiments are confined to mathematical reasoning (GSM8K, MATH-500) with binary correctness rewards; whether the same gradient dichotomy holds for code generation, dialogue, or softer reward-model signals remains untested.
- **No custom sparse kernels yet**: Training currently masks dense $\mathbf{B}$ gradients via hooks ($\nabla \odot \mathbf{m}$), so runtime memory and FLOPs do not yet realize the theoretical $O(k)$ adapter cost. Building sparse LoRA kernels and testing communication savings beyond 7B are left for future work.
- **Static pre-training masks and manual $\alpha$-scaling**: Circuits are fixed at initialization and rely on scaling $\alpha = 32 \times r$ to offset sparse update norms. In continual learning or long-horizon distribution shifts, periodic mask refreshment or adaptive scaling could prevent early-stage lock-in.
- **Concrete next steps**: Explore block-sparse or semi-structured variants that map cleanly onto GPU Tensor Cores for real wall-clock speedups, and combine initialization circuit discovery with QLoRA or distributed RL to test gradient-communication compression at 32B–70B scales.

## Related Work & Insights
- **vs VeRA / FourierFT / LoRA-XS / Morris et al. (2026)**: Fixed-basis and random-projection PEFT methods shrink parameter counts without using data-driven placement; this paper keeps standard $\mathbf{B}\mathbf{A}$ parameterization and shows that under base-model GRPO, uninformed random placement fails completely while gradient-informed selection recovers full LoRA.
- **vs AdaLoRA / SoRA / SparseAdapter / LoRA-Drop**: Prior adaptive-rank and adapter-pruning methods allocate or prune budget at the rank or layer level during or after training. Here, element-level sparsity is determined in one shot at $\mathbf{B}=\mathbf{0}$ before training, avoiding iterative schedules and outperforming coarser row-level selection under GRPO.
- **vs SNIP / Wanda / Movement Pruning**: Classical sensitivity and weight-magnitude pruning metrics are tested directly in the paper's ablations; Weight Magnitude (34.2%) and Wanda (44.8%) break down under GRPO, whereas pure gradient-statistic scores ($\hat{S}$, $\hat{F}$) are the only methods that beat random across all tested models and regimes.
- **vs LoRA-FA**: LoRA-FA freezes $\mathbf{A}$ to reduce activation memory in dense LoRA; this work establishes that $\mathbf{B}$-only allocation is essential at extreme sparsity to avoid zero-gradient waste at initialization, then solves which elements inside $\mathbf{B}$ should train.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly formalizes LoRA parameter placement and explains the SFT-vs-RL divergence through measurable gradient geometry.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers 1.5B–8B base/instruct LLMs, VLMs, SFT, GRPO, OOD transfer, causal knockout, SVD anatomy, and dynamics, though RL is limited to math and lacks sparse-kernel speedups.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, well-structured narrative linking empirical observation, mechanistic explanation, synthetic validation, and thorough appendix ablations.
- Value: ⭐⭐⭐⭐☆ High practical and conceptual value: a 10-second pre-training diagnostic that unlocks ultra-sparse RL fine-tuning and acts as an implicit OOD regularizer.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] Come Together, But Not Right Now: A Progressive Strategy to Boost Low-Rank Adaptation](../../ICML2025/model_compression/come_together_but_not_right_now_a_progressive_strategy_to_boost_low-rank_adaptat.md)
- [\[ICLR 2027\] Parameter-Efficient Temporal Domain Generalization](parameter-efficient_temporal_domain_generalization.md)
- [\[ACL 2025\] CoLA: Collaborative Low-Rank Adaptation](../../ACL2025/model_compression/cola_collaborative_low-rank_adaptation.md)
- [\[ACL 2025\] BeamLoRA: Beam-Constraint Low-Rank Adaptation](../../ACL2025/model_compression/beamlora_beam_constraint_lora.md)
- [\[ACL 2025\] Low-Rank Interconnected Adaptation across Layers](../../ACL2025/model_compression/low-rank_interconnected_adaptation_across_layers.md)

</div>

<!-- RELATED:END -->

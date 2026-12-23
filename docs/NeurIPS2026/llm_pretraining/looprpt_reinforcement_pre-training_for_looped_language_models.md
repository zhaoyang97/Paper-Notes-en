---
title: >-
  [Paper Note] LoopRPT: Reinforcement Pre-Training for Looped Language Models
description: >-
  [NeurIPS 2026][LLM Pretraining][Looped Language Models] Addressing the structural mismatch between implicit multi-step latent computation and sparse token-level rewards in looped language models, LoopRPT introduces a reinforcement pre-training framework that leverages high-entropy token selection, step-wise dense rewards anchored by a dynamic EMA teacher, and noisy latent rollouts to improve intermediate representation quality and achieve Pareto dominance in accuracy-computat…
tags:
  - "NeurIPS 2026"
  - "LLM Pretraining"
  - "Looped Language Models"
  - "Reinforcement Pre-Training"
  - "Latent Reasoning"
  - "Adaptive Early Exit"
  - "EMA Teacher"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_pretraining/looprpt_reinforcement_pre-training_for_looped_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_pretraining/looprpt_reinforcement_pre-training_for_looped_language_models/) for clean math rendering, diagrams, and cross-venue search.

# LoopRPT: Reinforcement Pre-Training for Looped Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2603.19714](https://arxiv.org/abs/2603.19714)  
**OpenReview**: [https://openreview.net/forum?id=h8EZBjmDcp](https://openreview.net/forum?id=h8EZBjmDcp)  
**Code**: Pending open-source (anonymous repository provided during review)  
**Area**: LLM Pre-training  
**Keywords**: Looped Language Models, Reinforcement Pre-Training, Latent Reasoning, Adaptive Early Exit, EMA Teacher  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_pretraining/looprpt_reinforcement_pre-training_for_looped_language_models/](https://en.papernotes.org/NeurIPS2026/llm_pretraining/looprpt_reinforcement_pre-training_for_looped_language_models/)  

## TL;DR
Addressing the structural mismatch between implicit multi-step latent computation and sparse token-level rewards in looped language models, LoopRPT introduces a reinforcement pre-training framework that leverages high-entropy token selection, step-wise dense rewards anchored by a dynamic EMA teacher, and noisy latent rollouts to improve intermediate representation quality and achieve Pareto dominance in accuracy-computation trade-offs.

## Background & Motivation
Modern large language models primarily exhibit multi-step reasoning through explicit chain-of-thought (CoT) token generation during post-training. While effective, this paradigm defers complex problem-solving to inference-time text generation, incurring heavy autoregressive decoding latency, quadratic KV-cache growth, and neglecting the dense structural information inherently available across massive pre-training corpora. In contrast, Looped Language Models (LoopLMs, such as Ouro) employ a parameter-shared recurrence backbone where hidden states are iteratively refined in continuous latent space. This architecture enables deep algorithmic thinking and dynamic early-exiting without increasing parameter footprints or emitting explicit intermediary tokens.

However, effectively incentivizing these recursive latent transitions using reinforcement learning (RL) remains a major open hurdle. Conventional Reinforcement Learning with Verifiable Rewards (RLVR) paradigms, such as GRPO, derive sparse reward signals solely from final answer tokens at the sequence terminus. This creates a severe structural mismatch when mapped onto looped architectures whose reasoning unfolds implicitly across internal recurrent iterations. The sparse output feedback fails to provide credit assignment across intermediate latent loops, causing unstable dynamic halting policies, premature early exits, and in many cases, catastrophic performance collapse across complex reasoning benchmarks.

To bridge this gap, the core tension lies in providing dense, stable, step-by-step reinforcement feedback directly to latent recurrent transitions using only unsupervised pre-training corpora. Emerging Reinforcement Pre-Training (RPT) paradigms reframe standard next-token prediction into a self-supervised reasoning task, turning ground-truth continuations into dense verifiable rewards. **Core idea: reframe next-token prediction into a latent next-token reasoning task, assigning step-wise reinforcement signals directly to internal recurrent iterations using an EMA teacher baseline and difficulty-aware time penalties, while jointly optimizing early-exit policies and intermediate representations via noisy latent rollouts.**

## Method

### Overall Architecture
LoopRPT is a reinforcement pre-training framework designed for looped language models to jointly strengthen intermediate latent representations and calibrate early-exit halting policies. The training execution proceeds in two coordinated stages: in the non-gradient forward stage, an Exponential Moving Average (EMA) teacher evaluates predictive uncertainty across sequence positions, filtering for the top-$\rho\%$ high-entropy hard tokens; on this subset, the teacher's reference exit step and per-step accuracy-latency reward table are constructed. In the gradient optimization stage, a deterministic pass computes step advantages to guide step-weighted representation learning on the backbone, while Gaussian perturbations injected into latent recurrence create stochastic rollouts to train the early-exit gate via group-normalized policy gradients.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Context Sequence x_{<t}"] --> B["High-Entropy Hard Token Selection<br/>Teacher final-step entropy H_t filters top-ρ% positions with highest gradient energy"]
    B --> C["Step-wise Dense Reward via EMA Teacher<br/>Determine teacher reference step t_{ref}, accuracy gain Δ_{acc}, and time penalty C(k)"]
    C --> D["Noisy Latent Rollouts & Policy Gradient<br/>Inject Gaussian noise ϵ~N(0,σ²I) to hidden states, optimize exit gate π_θ via group advantage"]
    C --> E["Step-Weighted Representation Learning<br/>Weight multi-step cross-entropy using ReLU(A) advantages and exit probabilities"]
    D --> F["Joint Multi-Objective Loss Optimization<br/>L = α L_{PG} + β L_{rep} + γ L_{ent} + δ L_{KL} with momentum update to EMA teacher"]
    E --> F
    F --> G["Optimized Looped LM<br/>Pareto dominance in accuracy vs. compute, early-step latent convergence"]
```

### Key Designs

**1. High-Entropy Hard Token Selection: Focusing on Informative Gradient Energy**  
Applying reinforcement training uniformly across every token in a corpus is inefficient, as the vast majority of tokens are trivial, contributing negligible training signals that dilute gradient updates. LoopRPT uses the EMA teacher model $\bar{\theta}$ unrolled to its maximum recursion depth $K$ to compute the predictive Shannon entropy across vocabulary $\mathcal{V}$:
$$H_t = -\sum_{v \in \mathcal{V}} p_{\bar{\theta}}(v \mid x_{<t}) \log p_{\bar{\theta}}(v \mid x_{<t})$$
For each training instance, the algorithm determines the row-wise quantile threshold $q_i$ corresponding to the $(1-\rho)$ percentile over valid response positions, selecting only the top $\rho=20\%$ highest-entropy tokens for reinforcement losses. Theoretical analysis demonstrates that the expected squared $\ell_2$-norm of the cross-entropy gradient is lower-bounded by $1 - \|\bar{p}\|_2^2 \ge 1 - e^{-H_t}$. Higher teacher entropy directly guarantees a strictly larger lower bound on expected gradient energy, ensuring that computational capacity and policy optimization concentrate on tokens requiring multi-step internal reasoning.

**2. Step-wise Dense Rewards via EMA Teacher: Stable Credit Assignment and Difficulty-Aware Penalties**  
Directly evaluating the student model against its own moving predictions induces severe target chasing and degenerative early halting. LoopRPT maintains a slowly evolving EMA teacher $\bar{\theta}$ (momentum $\phi=0.995$), establishing a stable reference step $t_{\text{ref}} = \min\{k: \sum_{j \le k} \pi_{\bar{\theta}}(j) \ge \tau\}$ at cumulative threshold $\tau$. The teacher's log-probability at this step serves as a stable baseline $b_{\text{ref}} = \ell_{\bar{\theta}}^{(t_{\text{ref}})}$, against which the student's step-$k$ accuracy gain is measured as $\Delta_{\text{acc}}(k) = \ell_\theta^{(k)} - b_{\text{ref}}$. To encourage earlier exits without forcing premature termination on difficult tokens, LoopRPT introduces a difficulty-aware time penalty $C(k) = \lambda_t (k - t_{\text{ref}})$, where the penalty weight $\lambda_t = \lambda_{\text{base}}(1 + \lambda_{\text{scale}}(1 - d_t))$ scales inversely with teacher reference entropy $d_t = \text{Clamp}(H_t^{\text{ref}}/\log|\mathcal{V}|, 0, 1)$. Easy tokens incur heavy penalties for redundant loops, whereas hard tokens receive relaxed budgets. Combining these yields the step-wise dense reward $R(k) = \Delta_{\text{acc}}(k) - C(k)$, which is normalized across steps $k=1,\dots,K$ to yield step advantage $\widehat{A}(k)$.

**3. Noisy Latent Rollouts & Step-Weighted Representation Learning: Joint Exploration and Latent Compression**  
Because LoopLM reasoning unfolds implicitly in latent space, exploring alternative computation paths cannot rely on token sampling. LoopRPT perturbs recurrent hidden states with isotropic Gaussian noise during multi-pass recurrence:
$$\mathbf{h}^{(k)} \leftarrow \mathbf{h}^{(k)} + \boldsymbol{\epsilon}^{(k)}, \quad \boldsymbol{\epsilon}^{(k)} \sim \mathcal{N}(0, \sigma^2 \mathbf{I})$$
Sampling $G=8$ perturbed rollouts per token smooths the discrete exit surface. Each rollout samples an exit step $t^{(g)} \sim \pi_\theta^{(g)}$ and retrieves reward $r^{(g)} = R(t^{(g)})$, updated via group-normalized policy gradients $\mathcal{L}_{\text{PG}}$. Concurrently, to elevate intermediate hidden state quality, a deterministic forward pass optimizes a step-weighted next-token objective $\mathcal{L}_{\text{rep}} = -\sum_{k=1}^K w_k \ell_\theta^{(k)}$, where weights $w_k = \text{softmax}[\pi_\theta(k)(1 + \text{ReLU}(\widehat{A}(k)))]$ amplify steps exhibiting both high exit confidence and positive reinforcement advantage. This compresses multi-step reasoning capabilities into earlier latent transitions.

### Loss & Training
The complete multi-task optimization objective integrates four weighted loss terms:
$$\mathcal{L} = \alpha \mathcal{L}_{\text{PG}} + \beta \mathcal{L}_{\text{rep}} + \gamma \mathcal{L}_{\text{ent}} + \delta \mathcal{L}_{\text{KL}}$$
1. **Policy Gradient Loss $\mathcal{L}_{\text{PG}}$**: $\mathcal{L}_{\text{PG}} = -\mathbb{E}_g [A^{(g)} \log \pi_\theta^{(g)}(t^{(g)})]$, driving exit-gate logits using group-normalized rollout advantages.
2. **Step-Weighted Representation Loss $\mathcal{L}_{\text{rep}}$**: optimizes the parameter-shared backbone across recurrent steps weighted by advantage-scaled exit probabilities.
3. **Exit Entropy Regularization $\mathcal{L}_{\text{ent}}$**: $\mathcal{L}_{\text{ent}} = -\mathbb{E}[\sum_k \pi_\theta(k) \log \pi_\theta(k)]$, preventing early policy collapse toward deterministic single-step exits.
4. **K3-Style KL Regularization $\mathcal{L}_{\text{KL}}$**: based on log-ratio $\Delta^{(k)} = \ell_{\bar{\theta}}^{(k)} - \ell_\theta^{(k)}$, applying surrogate $\mathrm{K3}^{(k)} = \exp(\Delta^{(k)}) - \Delta^{(k)} - 1$ to maintain bounded student-teacher drift.

Training utilizes $\alpha=1.0, \beta=1.0, \gamma=0.01, \delta=0.0001$, noise scale $\sigma=0.1$, penalty base $\lambda_{\text{base}}=0.02, \lambda_{\text{scale}}=0.5$, and selection ratio $\rho=0.2$. The model is optimized using AdamW across 8 NVIDIA A100 GPUs for 3 epochs with a maximum sequence length of 4096, warmup ratio 0.03, cosine decay, and learning rate $5 \times 10^{-6}$. The EMA teacher updates with momentum $\phi=0.995$ after each parameter update.

## Key Experimental Results

### Main Results
LoopRPT was evaluated on the Omni-Math validation set (200 held-out competition problems) and multiple downstream benchmarks using Ouro-1.4B and Ouro-2.6B, comparing against non-recursive models (Qwen3, Llama3.2, Gemma3) and compute-matched controls.

Next-token reasoning (NTR) accuracy and average exit steps across difficulty tiers (Table 1):

| Model | Setting | Easy Acc (↑) | Easy Avg Step (↓) | Medium Acc (↑) | Med Avg Step (↓) | Hard Acc (↑) | Hard Avg Step (↓) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-1.7B | Vanilla (NTP) | 47.49 | – | 32.18 | – | 19.19 | – |
| Qwen3-1.7B | + CoT | 10.70 (-36.79) | – | 8.60 (-23.58) | – | 7.44 (-11.75) | – |
| Ouro-1.4B | Peak (K=4) | 74.62 | 4.00 | 57.28 | 4.00 | 33.79 | 4.00 |
| Ouro-1.4B | + LoopRPT (Peak) | **75.38 (+0.76)** | 4.00 | **58.29 (+1.01)** | 4.00 | **34.74 (+0.95)** | 4.00 |
| Ouro-1.4B | Adaptive Exit | 74.40 | 3.34 | 57.20 | 3.53 | 33.91 | 3.75 |
| Ouro-1.4B | + LoopRPT (Adap.) | **75.00 (+0.60)** | **2.50 (-0.84)** | **57.72 (+0.52)** | **2.81 (-0.72)** | **34.82 (+0.91)** | **3.07 (-0.68)** |
| Ouro-2.6B | Peak (K=4) | 74.33 | 4.00 | 57.19 | 4.00 | 34.52 | 4.00 |
| Ouro-2.6B | + LoopRPT (Peak) | **76.89 (+2.56)** | 4.00 | **61.15 (+3.96)** | 4.00 | **38.10 (+3.58)** | 4.00 |
| Ouro-2.6B | Adaptive Exit | 74.51 | 3.24 | 57.35 | 3.35 | 34.35 | 3.51 |
| Ouro-2.6B | + LoopRPT (Adap.) | **76.07 (+1.56)** | **2.05 (-1.19)** | **60.21 (+2.86)** | **2.18 (-1.17)** | **37.24 (+2.89)** | **2.28 (-1.23)** |

Compute-matched control experiments on downstream tasks (Table 3), where all arms share identical checkpoints, datasets, step budgets, and training schedules:

| Scale | Objective Variant | NTR-Hard | GSM8K | MATH500 | BBH | MBPP+ | ARC-C | HellaSwag |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1.4B | Ouro Base | 33.91 | 78.17 | 20.60 | 70.97 | 60.85 | 60.95 | 74.30 |
| 1.4B | ++ Continued-NTP | 34.29 | 77.63 | 29.40 | 71.10 | 62.17 | 60.58 | 74.51 |
| 1.4B | ++ GRPO / RLVR | 33.00 | 4.17 | 12.60 | 28.84 | 20.58 | 49.23 | 74.36 |
| 1.4B | ++ LoopRPT | **34.82** | **78.92** | **37.00** | **71.37** | **63.76** | **61.10** | **74.93** |
| 2.6B | Ouro Base | 34.35 | 81.76 | 43.00 | 77.98 | 64.81 | 66.12 | 79.28 |
| 2.6B | ++ Continued-NTP | 35.21 | 82.41 | 43.20 | 78.19 | 63.76 | 66.75 | 79.74 |
| 2.6B | ++ GRPO / RLVR | 33.00 | 6.63 | 18.00 | 29.36 | 57.58 | 49.89 | 78.07 |
| 2.6B | ++ LoopRPT | **37.24** | **85.36** | **43.50** | **78.24** | **65.08** | **66.89** | **80.03** |

### Ablation Study
Ablation analysis on Ouro-1.4B isolating the effect of each algorithmic component on Hard and Overall next-token reasoning (Table 5):

| Configuration Variant | Hard Peak Acc | Hard Adap Acc | Hard Avg Step | Overall Peak Acc | Overall Adap Acc | Overall Avg Step | Key Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Full LoopRPT** | **34.74** | **34.82** | **3.07** | **56.14** | **55.85** | **2.79** | Optimal trade-off between accuracy and exit step count |
| w/o Gaussian Noise | 34.69 | 34.76 | 3.29 (↑) | 55.86 | 55.57 | 3.17 (↑) | Latency increases; latent stochasticity is crucial for exploration |
| w/o $\mathcal{L}_{\text{PG}} + \mathcal{L}_{\text{KL}}$ | 34.59 | 34.17 | 3.28 (↑) | 55.89 | 55.51 | 3.14 (↑) | Policy gradient and trust-region anchor are vital for early-exit calibration |
| w/o $\mathcal{L}_{\text{rep}} + \mathcal{L}_{\text{ent}}$ | 34.02 | 33.75 | 3.46 (↑) | 55.52 | 55.19 | 3.24 (↑) | **Largest degradation**; intermediate representation shaping is essential |
| w/o Token Selection | 34.60 | 34.52 | 2.89 (↓) | 55.76 | 55.41 | 2.49 (↓) | Substantially degrades Hard token accuracy by overfitting easy transitions |
| w/o Time Penalty $C(k)$ | 34.57 | 34.80 | 3.30 (↑) | 55.94 | 55.78 | 3.19 (↑) | Computation steps increase significantly without early halting incentives |

### Key Findings
- **Standard Token-Level RLVR Fails on Recurrent Loops**: Direct application of GRPO with sparse final-token rewards leads to severe collapse across multi-step reasoning tasks (GSM8K plunges from 81.76% to 6.63%; BBH falls from 77.98% to 29.36%). This empirically validates the theoretical credit assignment failure over implicit latent iterations.
- **Pareto Dominance in Computation vs. Accuracy**: On Ouro-2.6B hard tokens, LoopRPT reduces average computation depth from 3.51 to 2.28 loops (saving 35% FLOPs) while simultaneously boosting prediction accuracy by +2.89%, translating into a 39.5% reduction in physical generation latency on A100 GPUs at 4096 context length.
- **Genuine Intermediate Representation Enhancement**: Per-step logit probing reveals that accuracy improvements are most pronounced at step 1 and step 2. This proves that LoopRPT genuinely compresses reasoning into fewer iterations rather than merely triggering superficial early halts.
- **Zero-Shot No-CoT Superiority**: Removing few-shot CoT prompting prompts (Table 10) demonstrates that LoopRPT's latent reasoning thrives without verbalized scaffolds: zero-shot GSM8K accuracy improves by +13.65% on 1.4B and +26.00% on 2.6B (reaching 67.32% vs. base 41.32%).

## Highlights & Insights
- **Reinforcement Pre-Training as a Paradigm for Latent Thinking**: Rather than relying on human annotations or task-specific verifiers, LoopRPT turns the vast, unlabelled next-token corpus into dense, self-supervised RL signals, opening a scalable path to train recurrent architectures.
- **EMA Teacher as a Low-Pass Anchor**: The slowly moving EMA reference prevents target chasing and self-distillation collapse, ensuring robust multi-step credit assignment across continuous recurrence states.
- **Continuous Latent Policy Gradients**: Injecting Gaussian perturbations directly into hidden activations allows smooth on-policy exploration and Monte Carlo advantage estimation without autoregressive token-generation overhead.

## Limitations & Future Work
- **Static Loop Depth Bound**: Training remains bounded by a predefined maximum recursion depth ($K=4$), potentially capping the upper limit of reasoning depth reachable during pre-training.
- **Domain Specialization**: Main pre-training is conducted primarily on mathematical reasoning corpora (Omni-Math); validating scaling laws across broad 10B+ models and general-domain mixtures remains an open goal.
- **Distribution-Shift Exit Calibration**: On out-of-distribution Olympiad-level benchmarks like AIME, adaptive exit thresholds may encounter calibration drift, highlighting the need for dynamically calibrated test-time halting.

## Related Work & Insights
- **vs. Ouro (Zhu et al., 2025)**: Ouro introduced looped language modeling with heuristic entropy early-exit, but suffered from unoptimized latent steps and credit-assignment failure under downstream RLVR; LoopRPT provides step-wise dense reinforcement pre-training that jointly optimizes latent representations and calibrated halting.
- **vs. Standard RPT (Dong et al., 2025; Hatamizadeh et al., 2025)**: Standard RPT treats forward passes in standard non-looped transformers as reasoning actions; LoopRPT generalizes this concept across the recurrent temporal dimension of looped architectures.
- **vs. RLTT (Williams & Tureci, 2026)**: While concurrent RLTT distributes rewards over latent paths, it operates as a post-training RLVR technique dependent on final answer verifiers; LoopRPT is a general self-supervised pre-training objective scalable to massive raw text.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering unification of reinforcement pre-training with looped language models via continuous latent rollouts.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous compute-matched controls (NTP, GRPO), cross-scale evaluation (1.4B/2.6B), internal step probing, and physical latency benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, elegant mathematical formulations, and rigorous theoretical grounding.
- Value: ⭐⭐⭐⭐⭐ Provides an impactful and compute-efficient paradigm for scaling test-time reasoning into compact, low-latency recurrent architectures.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models](how_much_is_one_recurrence_worth_iso_depth_scaling_laws_for_looped_language_mode.md)
- [\[NeurIPS 2026\] Looped Diffusion Language Models](looped_diffusion_language_models.md)
- [\[NeurIPS 2026\] Extracting Training Data from Diffusion Language Models via Infilling](https://en.papernotes.org/NeurIPS2026/llm_pretraining/extracting_training_data_from_diffusion_language_models_via_infilling/)
- [\[NeurIPS 2026\] Synthetic Pre-Pre-Training Improves Language Model Robustness to Noisy Pre-Training Data](https://en.papernotes.org/NeurIPS2026/llm_pretraining/synthetic_pre-pre-training_improves_language_model_robustness_to_noisy_pre-train/)
- [\[NeurIPS 2026\] Scratchpad Patching: Decoupling Compute from Patch Size in Byte-Level Language Models](https://en.papernotes.org/NeurIPS2026/llm_pretraining/scratchpad_patching_decoupling_compute_from_patch_size_in_byte-level_language_mo/)

</div>

<!-- RELATED:END -->

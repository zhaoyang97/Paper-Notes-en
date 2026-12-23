---
title: >-
  [Paper Note] Next Thoughts Are Distributions: Generative Autoregressive Reasoning in the Latent Space
description: >-
  [ICLR 2027][LLM Reasoning][Latent Reasoning] Autoregressive Thought Flow (ATF) pairs a causal Transformer with a lightweight Rectified Flow head to model each next continuous thought as a multimodal distribution, improving OlympiadBench Pass@100 by 34.6 points and speeding up inference by up to 6.40x over text CoT.
tags:
  - ICLR 2027
  - LLM Reasoning
  - Latent Reasoning
  - Autoregressive Thought Flow
  - Rectified Flow
  - Reinforcement Learning
date: 2026-12-19
content_hash: 1725534c825e6993
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_reasoning/next_thoughts_are_distributions_generative_autoregressive_reasoning_in_the_laten/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_reasoning/next_thoughts_are_distributions_generative_autoregressive_reasoning_in_the_laten/) for clean math rendering, diagrams, and cross-venue search.

# Next Thoughts Are Distributions: Generative Autoregressive Reasoning in the Latent Space

**Conference**: ICLR 2027  
**arXiv**: [2609.33271](https://arxiv.org/abs/2609.33271)  
**OpenReview**: [https://openreview.net/forum?id=dPh6tE8IQm](https://openreview.net/forum?id=dPh6tE8IQm)  
**Area**: Reasoning  
**Keywords**: latent reasoning, autoregressive thought flow, diffusion head, Rectified Flow, reinforcement learning  
**Web**: [https://en.papernotes.org/ICLR2027/llm_reasoning/next_thoughts_are_distributions_generative_autoregressive_reasoning_in_the_laten/](https://en.papernotes.org/ICLR2027/llm_reasoning/next_thoughts_are_distributions_generative_autoregressive_reasoning_in_the_laten/)  

## TL;DR
This paper introduces Autoregressive Thought Flow (ATF), which pairs a causal Transformer with a lightweight Rectified Flow diffusion head to model each next continuous thought as a multimodal distribution, preserving variable-length autoregressive reasoning and test-time exploration while improving OlympiadBench Pass@100 by 34.6 points over the strongest baseline and achieving up to 6.40x end-to-end speedup over text CoT.

## Background & Motivation
Complex reasoning problems rarely have a single valid next step: a math problem can often be solved along several distinct intermediate derivations. Explicit chain-of-thought (CoT) naturally supports multi-path sampling and supervision through a softmax over a discrete vocabulary, but serializing every intermediate step into natural-language tokens makes inference expensive. Continuous latent reasoning methods (such as Coconut, CODI, Soft Thinking, and CoLaR) compress intermediate computation into compact vectors in latent space, yet leaving behind a fixed vocabulary raises a fundamental problem: how should a continuous model represent multiple distinct, equally plausible next thoughts?

Existing latent reasoning approaches face a sharp trade-off. Point-estimate regression (MSE) and unimodal Gaussian heads tend to suffer from mode collapse at branching points—averaging incompatible valid continuations into a blurry single trajectory and turning continuous reasoning into an effectively single-threaded process. Conversely, diffusion-based latent reasoners such as LaDiR can represent multimodal continuous distributions, but they denoise an entire trajectory bidirectionally at the sequence level, which breaks the causal autoregressive structure of pretrained LLMs, makes variable-length thinking unnatural, and requires invoking the full backbone at every denoising step.

This paper decouples deciding *what continuations are plausible* from *sampling a concrete continuation*. A pretrained causal Transformer maintains the autoregressive context and produces a conditioning state, while a lightweight generative flow head models the multimodal distribution of the immediate next thought. **Core idea: Autoregressive Thought Flow (ATF) extracts non-redundant causal continuous thought targets with a frozen Causal-Register VAE (CR-VAE) and attaches a lightweight Rectified Flow head to a causal autoregressive backbone to sample continuous thoughts step by step and feed them back into the KV cache, unlocking multimodal solution coverage, classifier-free guidance (CFG) exploration control, and end-to-end latent reinforcement learning without sacrificing variable-length autoregression.**

## Method

### Overall Architecture
ATF formats each reasoning episode as a hybrid sequence `[Prompt] <latent> z_1, ..., z_T </latent> [Answer]`, where discrete tokens use the backbone's embedding table and continuous thought vectors $z_t$ are projected into the same input embedding space. Before training ATF, an independent Causal-Register VAE (CR-VAE) is trained offline and frozen to compress text rationales into ordered, non-redundant sequences of continuous latent registers $Z$.

During supervised fine-tuning and inference, the causal Transformer backbone reads the prompt and previously realized thoughts to emit a conditioning state $h_t$. A lightweight Rectified Flow head integrates from Gaussian noise conditioned on $h_t$ to sample the next continuous thought $z_t$, which is appended to the history to update the KV cache. This loop repeats until an adaptive stopping criterion fires or the maximum latent budget is reached, after which `</latent>` is appended and the language modeling head decodes the final text answer. At inference time, classifier-free guidance (CFG) modulates distribution concentration, and an optional post-SFT two-level reinforcement learning stage (ATF-RL) refines both latent trajectories and answer decoding.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Prompt + Text Rationale"] --> B["Offline Causal-Register Encoding<br/>Frozen CR-VAE Extracts Residual Latent Sequence Z"]
    B -->|SFT Continuous Targets| C["Autoregressive Thought Flow<br/>Causal Backbone + Lightweight Rectified Flow Head"]
    C -->|Sample Next Thought at Inference| D["Classifier-Free Guidance & Adaptive Stopping<br/>CFG Mode Control + Stop-Margin Criterion"]
    D -->|Continue Thinking: Update KV Cache| C
    D -->|Stop Triggered: Append /latent| E["LM Head Decodes Final Text Answer"]
    E -->|Optional Post-Training: N Latent x M Answers| F["Two-Level Latent-Text RL<br/>Flow-GRPO Optimizes Latent & Text Policies"]
```

### Key Designs

**1. Offline Causal-Register Encoding: Constructing Non-Redundant Continuous Thought Targets**

Training an autoregressive latent reasoner requires ground-truth sequences of continuous thoughts, yet standard block-based VAEs encode text chunks independently, duplicating prefix context across blocks and breaking the causal chain required for autoregressive prediction. CR-VAE instead treats a rationale as a cumulative causal process: it splits the text rationale into ordered 512-token chunks, inserts stochastic register tokens after each chunk, and conditions each register's Gaussian posterior on the prompt, text prefix, and all prior registers:

$$q_\phi(z_t \mid X, x_{\le t}, z_{<t}) = \mathcal{N}\!\left(\mu_t, \operatorname{diag}(\sigma_t^2)\right)$$

Because each register is conditioned on $z_{<t}$, it is forced to encode only the **residual reasoning information** introduced by the new chunk rather than repeating earlier context. CR-VAE is trained with the standard ELBO objective $\mathcal{L}_{\mathrm{CR\text{-}VAE}} = \mathcal{L}_{\mathrm{rec}} + \beta \mathcal{L}_{\mathrm{KL}}$ under a compression curriculum from 2:1 to 128:1 (ending with 4 registers per 512-token chunk) and then frozen. Offline, it serves as a reasoning tokenizer providing supervision targets $Z$; at benchmark evaluation time, it is never used to select answers and acts purely as an interpretability lens to decode generated thoughts back into natural language.

**2. Autoregressive Thought Flow: Modeling Multimodal Next Thoughts with a Lightweight Flow Head**

Deterministic MSE regression collapses multiple valid continuations into an averaged trajectory, while sequence-level block diffusion (LaDiR) requires running the full LLM backbone at every denoising step over a fixed trajectory length. ATF retains autoregressive factorization $p_\theta(Z \mid X) = \prod_{t=1}^{T} p_\theta(z_t \mid z_{<t}, X)$: the causal backbone runs once per thought to produce $h_t$, and a lightweight conditional Rectified Flow head models $p_\theta(z_t \mid h_t)$. Given target register $z_t$ and noise $\epsilon \sim \mathcal{N}(0, I)$, linear interpolation $Z_\tau = \tau z_t + (1-\tau)\epsilon$ over flow time $\tau \in [0, 1]$ trains the velocity network $v_\psi(Z_\tau, \tau, h_t)$ to predict the straight noise-to-target vector:

$$\mathcal{L}_{\mathrm{flow}} = \mathbb{E}_{t,\tau,\epsilon}\!\left[\left\|v_\psi(Z_\tau, \tau, h_t) - (z_t - \epsilon)\right\|_2^2\right]$$

During training, multiple flow times are evaluated in parallel per conditioning state $h_t$ to lower gradient variance. At inference time, integrating the flow head for 24 steps from fresh Gaussian noise produces the next continuous thought $z_t$, which is fed back into the backbone KV cache. Separating heavy causal conditioning from lightweight multimodal sampling preserves dynamic, variable-length reasoning at a fraction of the compute of full-backbone diffusion.

**3. Classifier-Free Guidance & Adaptive Stopping: Controlling Test-Time Exploration and Compute**

Continuous latent space lacks a built-in temperature softmax for balancing single-sample accuracy (exploitation) against multi-sample coverage (exploration). Because ATF uses a conditional flow head, it inherits Classifier-Free Guidance (CFG) at zero architectural cost: during training, $h_t$ is dropped with probability $p_{\mathrm{uncond}}$ to jointly learn an unconditional velocity field, and at inference time the guided field is extrapolated with scale $\gamma$:

$$\tilde{v}_\tau = v_\psi(Z_\tau, \tau, \emptyset) + \gamma\left(v_\psi(Z_\tau, \tau, h_t) - v_\psi(Z_\tau, \tau, \emptyset)\right)$$

Larger $\gamma$ concentrates sampling around high-confidence continuations (improving Pass@1), whereas smaller $\gamma$ preserves wider multimodal spread (boosting diversity and Pass@16 / Pass@100). Meanwhile, termination is supervised directly from $h_t$: during inference, stopping is checked every 4 latent steps and fires when the stop token is the top-1 prediction with a top-1/top-2 logit margin exceeding $m$ (capped at 32 steps). Test-time compute can thus scale both longitudinally (larger $m$ for deeper thinking) and laterally (independent latent rollouts that cover diverse solutions even under greedy text decoding).

**4. Two-Level Latent-Text RL: Decoupling Credit Assignment Across Latent Paths and Answer Decoding**

Post-SFT latent reasoning involves two sources of randomness: sampling the latent trajectory and decoding the final text answer. Updating solely on binary answer correctness lets a lucky text completion over-reward a mediocre latent path, and flow-sampled continuous thoughts have no tractable categorical token probability. ATF-RL extends GRPO by sampling $N$ latent trajectories per prompt and decoding $M$ text answers per trajectory. Scoring each latent trajectory by its mean answer accuracy $\bar{r}_n$ against the group baseline $b$ yields two decoupled advantages:

$$A_n^{\mathrm{lat}} = \bar{r}_n - b, \qquad A_{n,m}^{\mathrm{text}} = r_{n,m} - \bar{r}_n$$

The text advantage compares sibling answers conditioned on the same latent history, isolating decoding quality, while the latent advantage averages over $M$ completions to reduce text-sampling noise. To assign gradients to flow sampling, ATF-RL follows Flow-GRPO by injecting fixed-variance Gaussian noise at selected denoising steps so those stochastic transitions carry tractable Gaussian log-density (or squared-error surrogate) scores, enabling joint clipped policy updates over the flow head and backbone while keeping CR-VAE frozen.

### Loss & Training
During SFT, discrete token cross-entropy and continuous next-thought flow matching are jointly optimized on the hybrid sequence:

$$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{CE}}(X_{\mathrm{discrete}}) + \lambda \mathcal{L}_{\mathrm{flow}}(Z_{\mathrm{latent}})$$

alongside stop-token classification supervision from $h_t$. For Qwen3 experiments, training mixes OpenMathReasoning, OpenR1Math, and DeepScaleR (filtering traces longer than 4096 tokens): CR-VAE is trained for 1 epoch at learning rate $3\times 10^{-5}$ with a 2:1 to 128:1 compression curriculum, frozen, and ATF is then trained for 1 epoch on the extracted latent trajectories.

Optional RL post-training maximizes the two-level clipped surrogate objective:

$$\mathcal{J}_{\mathrm{RL}} = \lambda_z \langle \mathcal{C}(\rho^z, A^{\mathrm{lat}}) \rangle_z + \lambda_y \langle \mathcal{C}(\rho^y, A^{\mathrm{text}}) \rangle_y$$

Setting $\lambda_z = 0$ performs answer-policy refinement of the shared backbone (used for Qwen3 ATF-RL in Table 1), whereas $\lambda_z > 0$ jointly updates the flow head and its conditioning backbone (used in the LLaMA-3.1-8B comparison in Table 2).

## Key Experimental Results

### Main Results
On Qwen3-1.7B and Qwen3-4B (Table 1, saved answers rescored with Math-Verify v0.9.0; continuous budget $\le 32$ latent steps), ATF outperforms matched deterministic MSE regression and capped discrete CoT while approaching or exceeding unbounded CoT with only 4–21 latent steps:

| Model & Method | Budget | GSM8K Acc / $N_{\text{think}}$ | MATH-500 Acc / $N_{\text{think}}$ | OlympiadBench Acc / $N_{\text{think}}$ | AMC 12 Acc / $N_{\text{think}}$ |
|---|---|---|---|---|---|
| **Qwen3-1.7B** Discrete CoT | $\infty$ | 79.15 / 1252 | 64.40 / 2582 | 27.37 / 4132 | 33.73 / 4127 |
| **Qwen3-1.7B** Discrete CoT | $\le 500$ | 76.65 / 438 | 63.20 / 494 | 22.20 / 501 | 25.30 / 501 |
| **Qwen3-1.7B** MSE regression | $\le 32$ | **82.41** / 4.0 | 62.40 / 4.1 | 27.88 / 4.6 | 37.35 / 4.6 |
| **Qwen3-1.7B** ATF (Ours) | 0 | 28.05 / 0 | 30.00 / 0 | 14.63 / 0 | 15.66 / 0 |
| **Qwen3-1.7B** ATF (Ours) | $\le 32$ | 79.76 / 4.2 | 66.80 / 4.9 | 30.46 / 6.5 | **42.17** / 6.4 |
| **Qwen3-1.7B** ATF-RL (Ours) | $\le 32$ | 81.73 / 4.0 | **69.00** / 4.9 | **32.19** / 6.1 | **42.17** / 5.7 |
| **Qwen3-4B** Discrete CoT | $\infty$ | 91.21 / 804 | 79.40 / 2020 | 44.58 / 3721 | 56.63 / 3469 |
| **Qwen3-4B** Discrete CoT | $\le 500$ | 72.18 / 430 | 36.00 / 492 | 6.88 / 501 | 13.25 / 501 |
| **Qwen3-4B** MSE regression | $\le 32$ | 90.98 / 4.0 | 75.40 / 15.4 | 39.59 / 8.6 | 44.58 / 4.0 |
| **Qwen3-4B** ATF (Ours) | 0 | 48.07 / 0 | 25.60 / 0 | 15.49 / 0 | 19.28 / 0 |
| **Qwen3-4B** ATF (Ours) | $\le 32$ | 91.28 / 4.1 | 78.40 / 6.8 | 42.51 / 8.1 | 56.63 / 8.0 |
| **Qwen3-4B** ATF-RL (Ours) | $\le 32$ | **92.04** / 5.3 | **78.60** / 12.9 | **44.41** / 21.4 | **57.83** / 20.8 |

In the LLaMA-3.1-8B multi-sample comparison (Table 2; baseline numbers from LaDiR, ATF trained on DART-MATH-derived data with joint RL—note this is a cross-paper protocol comparison rather than a matched ablation), ATF's multimodal next-thought distribution dramatically widens the Pass@100 gap:

| Family | Method | MATH-500 Pass@1 / Pass@100 | GSM8K Pass@1 / Pass@100 | OlympiadBench Pass@1 / Pass@100 |
|---|---|---|---|---|
| Hidden states | Coconut | 37.3 / 39.3 | 68.3 / 74.3 | 5.8 / 6.3 |
| Hidden states | CODI | 38.5 / 45.1 | 76.3 / 81.7 | 7.6 / 14.8 |
| Hidden states | TaH+ | 46.1 / 49.4 | **85.9** / 89.7 | 12.2 / 15.2 |
| Token-based | Disc. Latent | 43.2 / 47.3 | 83.9 / 88.6 | **13.3** / 17.8 |
| Token-based | Soft Think | 44.3 / 46.7 | 83.7 / 86.6 | 10.4 / 13.1 |
| Block diffusion | LaDiR | **46.2** / 63.7 | 84.8 / 93.7 | 12.9 / 15.3 |
| Next-thought flow | ATF (Greedy, $T_{\text{text}}=0$) | 43.2 / 71.6 | 84.9 / 93.1 | 13.0 / 38.9 |
| Next-thought flow | ATF ($T_{\text{text}}=0.7$) | 42.2 / **83.2** | 84.6 / **97.6** | 12.7 / **52.4** |

Furthermore, under a strictly matched LLaMA-3.2-1B-Instruct GSM8K-Aug/MATH setup against the unimodal Gaussian baseline CoLaR (Table 3, mean over 5 runs), ATF improves GSM8K accuracy from 26.8% to **30.17%** and MATH accuracy from 7.08% to **8.59%**, while cutting average MATH latent steps from 16.1 down to **7.17**.

### Ablation Study
Varying the CFG scale $\gamma$ on AIME 24/25 with Qwen3-4B-Base ATF (Table 4) demonstrates a clean exploration–exploitation trade-off:

| Config (CFG $\gamma$) | AIME 24 Pass@1 / Pass@16 / Diversity | AIME 25 Pass@1 / Pass@16 / Diversity | Note |
|---|---|---|---|
| $\gamma = 1.0$ | 8.54 / **30.00** / **0.7503** | 6.25 / **23.33** / **0.7518** | Lowest guidance preserves broad multimodal spread and peak coverage |
| $\gamma = 2.5$ | 9.38 / 26.67 / 0.6357 | **7.08** / 20.00 / 0.6407 | Moderate guidance lifts single-sample accuracy with slight coverage drop |
| $\gamma = 5.0$ | **9.58** / 26.67 / 0.4147 | 6.88 / 20.00 / 0.4499 | Strong guidance concentrates on high-confidence modes; diversity drops sharply |

Ablating the CR-VAE compression ratio on Qwen3-1.7B-Base (Appendix Table 8) reveals a clear separation between surface-token reconstruction fidelity and downstream reasoning utility:

| CR-VAE Compression | AR Token Recon Acc (%) | GSM8K Acc (%) | OlympiadBench Acc (%) | Note |
|---|---|---|---|---|
| 16:1 | 99.1 | 76.80 | 20.31 | Near-lossless token reconstruction but higher latent redundancy |
| 64:1 | 75.2 | 78.09 | **22.03** | Discarding surface phrasing improves harder Olympiad reasoning |
| 128:1 | 25.7 | **80.52** | 21.17 | Low token-level fidelity yet strongest GSM8K accuracy |

### Key Findings
- **Latent sampling itself drives solution diversity**: In Table 2, even with completely deterministic greedy text decoding (`ATF (Greedy)`), sampling latent trajectories alone beats LaDiR's Pass@100 on MATH-500 (71.6% vs. 63.7%) and OlympiadBench (38.9% vs. 15.3%). With $T_{\mathrm{text}}=0.7$, ATF beats the strongest prior baseline by 19.3 points on average across the three benchmarks and by 34.6 points on OlympiadBench.
- **Compact latent traces rival unbounded CoT, and RL allocates compute by difficulty**: On Qwen3-4B, ATF uses only 4–8 latent steps to match or exceed unbounded CoT (800–3500 tokens) on GSM8K (91.28%) and AMC 12 (56.63%). Adding ATF-RL keeps easy problems short (5.3 steps on GSM8K) while extending latent thinking on competition math (21.4 steps on OlympiadBench, 20.8 on AMC 12) to reach 44.41% and 57.83%.
- **Zero-thought ablation confirms genuine latent computation**: Disabling latent steps (budget = 0) drops Qwen3-4B MATH-500 accuracy from 78.40% to 25.60%, confirming that performance relies on intermediate latent computation rather than direct answer memorization.
- **Lightweight flow head delivers major end-to-end and per-thought speedups**: Profiled on one RTX PRO 6000 (batch size 1, 24 flow-head steps per thought), Qwen3-4B ATF achieves **3.49x–6.40x** end-to-end latency reduction over text CoT (OlympiadBench drops from 51.86 s to 8.15 s, with only 0.26 s spent on latent thinking). Under matched LLaMA-3.1-8B 5.5:1 conditions, ATF costs 25.2 GFLOPs / 35.8 ms per thought versus 697.9 GFLOPs / 207.0 ms for 50-step LaDiR.
- **Higher compression helps reasoning, while coverage vs. majority vote can diverge**: At 128:1 compression, token reconstruction drops to 25.7% yet GSM8K peaks at 80.52%, confirming high surface redundancy in discrete CoT. In Appendix Table 11 ($K=16$), ATF beats MSE on both Pass@16 (79.80% vs. 77.60%) and self-consistency (73.00% vs. 69.00%) on MATH-500, but on AMC 12 its higher Pass@16 (74.70% vs. 72.29%) comes with lower majority-vote accuracy (57.83% vs. 62.65%), showing that broader mode coverage does not automatically concentrate the majority vote.

## Highlights & Insights
- **Decoupling causal conditioning from multimodal next-thought sampling**: Inspired by MAR and next-token diffusion, running the LLM backbone once per thought and confining all 24 denoising steps to a lightweight Rectified Flow head preserves pretrained KV caching and variable-length autoregression while cutting per-thought compute by more than 27x relative to 50-step full-backbone diffusion (LaDiR).
- **Causal residual encoding and the reconstruction–reasoning decoupling**: Conditioning each CR-VAE register on prior registers eliminates cross-chunk duplication; more strikingly, the 128:1 compression ablation proves that latent reasoning needs compressed semantic state transitions rather than verbatim token fidelity.
- **Transferable two-level advantage decoupling ($A^{\mathrm{lat}}$ vs. $A^{\mathrm{text}}$)**: Any two-stage system that first samples a latent plan or internal state and then decodes an explicit output faces confounded credit assignment. Nested $N \times M$ rollouts with group-mean and trajectory-mean baselines offer a clean, low-variance RL recipe applicable to hierarchical agents, latent planning, and code sketching.

## Limitations & Future Work
- **Single-sample Pass@1 and mode selection still lag top baselines in some settings**: On LLaMA-3.1-8B, ATF dominates Pass@100 but trails LaDiR (46.2% vs. 42.2% on MATH-500) and Discrete Latent (13.3% vs. 12.7% on OlympiadBench) at Pass@1, and shows lower self-consistency than MSE on AMC 12. Pairing ATF with a latent process reward model or verifier to pick the best sampled trajectory is a clear next step.
- **End-to-end runtime is now bottlenecked by final text answer decoding**: Latency profiling shows latent thinking takes only 0.22–0.41 s, whereas decoding the final text answer still consumes 3.80–9.56 s (over 90% of total runtime). Shortening verbose answer explanations or combining ATF with speculative decoding is needed to unlock further wall-clock gains.
- **Frozen offline CR-VAE and math-only evaluation**: The latent geometry is fixed by an offline CR-VAE without joint end-to-end co-evolution with ATF, and all experiments focus solely on mathematical reasoning benchmarks, leaving generalization to code generation, multi-hop QA, and open-ended planning untested.
- **Cross-paper baseline protocol differences**: Table 2 reuses published baseline numbers from LaDiR under different training data (e.g., DART-MATH-derived data) and RL recipes; a fully controlled head-to-head benchmark under identical corpora and compute budgets would strengthen the comparison.

## Related Work & Insights
- **vs Coconut / CODI / Soft Thinking**: These methods feed back hidden states or soft token distributions for continuous reasoning, but remain largely single-threaded per step; ATF explicitly models each next thought as a conditional multimodal distribution, unlocking much stronger multi-sample coverage while retaining autoregression.
- **vs CoLaR**: CoLaR is the closest stochastic next-thought baseline, using a unimodal Gaussian head; ATF upgrades this to a multimodal Rectified Flow head, achieving higher accuracy on both GSM8K and MATH under the exact same LLaMA-3.2-1B-Instruct recipe while more than halving MATH latent steps.
- **vs LaDiR**: LaDiR applies sequence-level block diffusion with full-backbone denoising over fixed-length trajectories; ATF preserves step-by-step causal autoregression and adaptive stopping while offloading denoising to a lightweight flow head, slashing per-thought FLOPs and achieving substantially higher Pass@100.
- **vs LatentLM / MAR**: Prior work pairs causal Transformers with next-token diffusion for continuous visual/multimodal generation; ATF adapts this interface to abstract reasoning and completes it with causal residual encoding (CR-VAE), adaptive stopping, and two-level Flow-GRPO reinforcement learning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulating each next continuous thought as a multimodal flow distribution atop a causal backbone—unified with CFG exploration control and two-level Flow-GRPO—directly solves latent mode collapse.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers Qwen3-1.7B/4B, LLaMA-3.1-8B, and LLaMA-3.2-1B across competition math benchmarks with CFG, compression, latency, and PCA/decoding analyses, though limited to math and with some cross-paper protocol differences.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, restrained and accurate math, well-aligned visualizations and qualitative excerpts, and transparent reporting of RL score-surrogate approximations in the appendix.
- Value: ⭐⭐⭐⭐⭐ Establishes a practical, reusable paradigm for test-time scaling and efficient thinking in continuous latent space with compelling compute efficiency and solution coverage.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] LaDi-RL: Latent Diffusion Reasoning Prevents Diversity Collapse in Reinforcement Learning](ladi-rl_latent_diffusion_reasoning_prevents_diversity_collapse_in_reinforcement_.md)
- [\[EMNLP 2026\] LatentEvolve: Self-Evolving Test-Time Scaling in Latent Space](../../EMNLP2026/llm_reasoning/latentevolve_self-evolving_test-time_scaling_in_latent_space.md)
- [\[ICLR 2026\] $\nabla$-Reasoner: LLM Reasoning via Test-Time Gradient Descent in Latent Space](../../ICLR2026/llm_reasoning/nabla-reasoner_llm_reasoning_via_test-time_gradient_descent_in_latent_space.md)
- [\[ICLR 2027\] Multi-Token Prediction and Alternative Tokenization Improve Learning Latent Multi-Hop Graph Search at Scale](multi-token_prediction_and_alternative_tokenization_improve_learning_latent_mult.md)
- [\[ICLR 2026\] FlowRL: Matching Reward Distributions for LLM Reasoning](../../ICLR2026/llm_reasoning/flowrl_matching_reward_distributions_for_llm_reasoning.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] On Trajectory-Aware Training for Masked Diffusion Language Models
description: >-
  [ICLR 2027][LLM (Other)][Masked Diffusion] Unifies progressive unmasking, continuous hidden-state carry, and truncated BPTT in PUMBA to match AR models on TinyGSM and cut NFEs by up to 26% on LLaDA-8B SFT.
tags:
  - ICLR 2027
  - "LLM (Other)"
  - Masked Diffusion Language Models
  - Trajectory-Aware Training
  - Truncated BPTT
date: 2026-12-19
content_hash: 51826621d56dbdc4
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_nlp/on_trajectory-aware_training_for_masked_diffusion_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_nlp/on_trajectory-aware_training_for_masked_diffusion_language_models/) for clean math rendering, diagrams, and cross-venue search.

# On Trajectory-Aware Training for Masked Diffusion Language Models

**Conference**: ICLR 2027  
**arXiv**: [2609.37974](https://arxiv.org/abs/2609.37974)  
**OpenReview**: [https://openreview.net/forum?id=QrfmwA02ec](https://openreview.net/forum?id=QrfmwA02ec)  
**Area**: LLM (Other)  
**Keywords**: Masked Diffusion Language Models, Trajectory-Aware Training, Progressive Unmasking, Truncated BPTT, Block Diffusion  
**Web**: [https://en.papernotes.org/ICLR2027/llm_nlp/on_trajectory-aware_training_for_masked_diffusion_language_models/](https://en.papernotes.org/ICLR2027/llm_nlp/on_trajectory-aware_training_for_masked_diffusion_language_models/)  

## TL;DR
This paper introduces PUMBA, a unified trajectory-aware training framework that combines progressive unmasking, continuous hidden-state carry, and truncated BPTT across steps, matching a same-size autoregressive model on TinyGSM while decoding multiple tokens per step and advancing the quality–NFE Pareto frontier on LLaDA-8B SFT under both full-canvas and block diffusion.

## Background & Motivation
Masked diffusion language models (MDMs) generate text by iteratively unmasking multiple tokens in parallel and have recently been scaled to large parameter counts in systems such as LLaDA, Dream, and Fast-dLLM. Despite this progress, standard MDM training and inference remain misaligned along two axes. First, training draws random masks independently of the model, whereas inference follows trajectories shaped by the denoiser's own confidence and an unmasking policy (such as top-$u$ or Fast-dLLM confidence thresholding), producing intermediate states rarely encountered during training. Second, because training examples are sampled independently, each denoising step only observes committed discrete tokens and has no access to the continuous computation performed at the previous step, nor any incentive to prepare useful state for subsequent steps.

Recent works tackle these gaps from separate directions: PUMA trains along policy-induced trajectories via progressive unmasking (PU), Loopholing and RCD propagate continuous representations across steps, and MetaState and Relay jointly optimize consecutive denoising steps. However, how these design choices interact remains poorly understood, and naive train–inference alignment breaks down in practice. Revealing as few tokens per step during training as at inference (small $u$) keeps each sequence in the batch for dozens to hundreds of consecutive updates, triggering severe local overfitting and collapsing sample diversity. Conversely, propagating gradients through discrete token commitments via estimators such as straight-through, Gumbel-Softmax, or REINFORCE underperforms, while replacing teacher forcing with sampled tokens (student forcing) introduces irreversible errors that contradict ground-truth targets at the remaining masked positions.

The authors map this design space systematically in a controlled setting before scaling the resulting insights to full-parameter supervised fine-tuning (SFT) at the 8B scale. **Core idea: unify trajectory-aware training in PUMBA (Progressive UnMasking with Backpropagation Across steps), which trains along policy-induced trajectories at a moderate reveal count $u$ to avoid local overfitting, caches continuous hidden states between consecutive steps, and optimizes multi-step losses jointly via truncated BPTT over a window of $W$ steps.**

## Method

### Overall Architecture
PUMBA replaces the single-step, independently masked updates of standard MDM training with a recurrent rollout along inference-policy trajectories. Starting from a fully masked response and a zero hidden-state carry, each training trajectory alternates between denoiser forward passes, confidence-based position selection, teacher-forced token reveals, and hidden-state propagation for a window of $W$ consecutive steps. At the end of each window, the model averages the normalized cross-entropy losses over the $W$ steps, executes one optimizer update with gradients flowing through the cached carries, and detaches the carry at the window boundary before continuing until the response is fully revealed. For large-scale instruction tuning on LLaDA-8B, PUMBA is deployed as a two-stage recipe—standard MDM SFT followed by a short 4,000-step PUMBA Post-SFT stage—supporting both full-canvas bidirectional attention and block-causal block diffusion.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: prompt + fully masked response<br/>initial carry h = 0"] --> B["Policy-Aligned Progressive Unmasking<br/>threshold τ + at least u positions"]
    B --> C["Continuous Hidden-State Carry<br/>zero-init LayerNorm injects prev. state"]
    C --> D["Windowed Truncated BPTT<br/>average W-step loss and backprop via h"]
    D -->|step < W and masks remain| B
    D -->|window full: update θ and stop-grad h| E["Advance next window or draw new sample"]
    E --> F["Output: trajectory-aware denoiser<br/>lower-NFE parallel decoding"]
```

### Key Designs

**1. Policy-Aligned Progressive Unmasking: narrowing mask shift without triggering local overfitting**

When training reveals as few tokens per step as inference (e.g., $u=2$), each sequence remains in the active batch for $J \approx L/u$ consecutive updates, violating the independence assumption of stochastic optimization. The model rapidly memorizes the active trajectories and then forgets already-revealed tokens, causing validation completion loss to degrade sharply below standard MDM. To verify whether looser alignment at larger $u$ still brings training masks closer to inference masks, the authors define the Mask Discrepancy using the squared maximum mean discrepancy with a Hamming-distance kernel:

$$D_{\mathrm{mask}}(t) = \mathbb{E}_{\mathbf{x}_0}\bigl[\mathrm{MMD}_k^2(P_{\mathrm{train}}, P_{\mathrm{inf}})\bigr], \qquad k(\mathbf{m}, \mathbf{m}') = \exp\bigl(-d_H(\mathbf{m}, \mathbf{m}') / \sigma\bigr)$$

Even when the effective training $u$ is an order of magnitude larger than the inference $u=2$, progressive unmasking keeps $D_{\mathrm{mask}}(t)$ substantially below MDM across noise levels. Furthermore, because general SFT response lengths vary widely (from 14 tokens at the 10th percentile to 778 at the 90th), the paper replaces PUMA's fixed stage-count schedule $K$ with a confidence-threshold rule matching Fast-dLLM inference: every trajectory starts fully masked, and each step commits all masked positions with confidence above $\tau=0.9$, topped up to at least $u$ most confident positions using ground-truth tokens (teacher forcing) so targets remain consistent with the visible context.

**2. Continuous Hidden-State Carry: crossing the discrete commitment barrier with zero extra forward passes**

Under vanilla progressive unmasking, collapsing each step's predicted distributions into discrete tokens discards everything the denoiser knew about alternative tokens and remaining masked positions. Following Loopholing's compact parameterization, PUMBA caches the final hidden state before the output projection, $h_j \in \mathbb{R}^{L \times d}$, and adds it to the next step's token embeddings through a LayerNorm initialized with zero weight and bias, yielding $(f_\theta(\cdot \mid \mathbf{x}_{t_j}, h_j), h_{j+1}) = f_{\mathrm{carry}}(\mathbf{x}_{t_j}, h_j)$.

This design brings two practical advantages. First, zero initialization ensures smooth warm-starting from an existing pretrained or SFT checkpoint, and caching the predecessor's hidden state along the PU rollout eliminates the auxiliary self-conditioning forward pass required by Loopholing (which added ~30% training time). Second, because the carry is generated by the model's own imperfect computation at the previous step while revealed tokens remain teacher-forced, it acts as a stable, weak form of student forcing that decisively outperforms discrete gradient bridges such as straight-through, Gumbel-Softmax, and REINFORCE.

**3. Windowed Truncated BPTT: extending temporal credit assignment across denoising steps**

With a single-step window ($W=1$), the denoiser learns to consume the incoming carry but receives no gradient signal to produce a better carry for future steps. PUMBA unrolls $W$ consecutive steps of the same trajectory per optimizer update and backpropagates their combined loss through the intermediate carries, detaching the carry ($h \leftarrow \mathrm{sg}[h]$) only at window boundaries. Each step's loss thus directly shapes the hidden states produced up to $W-1$ steps earlier.

The authors formalize this benefit under a contractive carry assumption and a Polyak–Łojasiewicz (PL) condition: at any regular stationary point $\theta_W$ of the truncated gradient, the excess KL divergence of the induced sampler $p_{\theta_W}$ shrinks quadratically as $W$ increases and vanishes when $W$ spans the full trajectory ($W=J$):

$$\mathrm{KL}(p^\star \| p_{\theta_W}) - \inf_\theta \mathrm{KL}(p^\star \| p_\theta) \le C \Bigl(\frac{J}{W} - 1\Bigr)^2$$

This bound explains why wider BPTT windows steadily improve accuracy and quality–NFE trade-offs across both TinyGSM and LLaDA-8B.

### Loss & Training
PUMBA retains the standard MDM masked cross-entropy objective normalized by the realized masking ratio, $\ell(\mathbf{x}_0, \mathbf{x}_{t_j}, h_j) = w(t_j) \sum_{i \in \mathcal{M}(\mathbf{x}_{t_j})} -\log f_\theta^i(x_0^i \mid \mathbf{x}_{t_j}, h_j)$, and averages the loss over the $W$ steps in each window so the update scale stays independent of $W$. For LLaDA-8B, the $1/t$ factor is capped at $\min(1/t, 5)$ following min-SNR weighting, paired with a $10^{-5}$ $z$-loss. Prompts are never masked; under full-canvas training, only response tokens and the first EOS enter the loss (excluding EOS canvas padding to prevent short-response collapse), whereas under block diffusion (block size 32), all blocks advance in lockstep via vectorized training and each block terminates in at most $\lceil 32/u \rceil$ steps.

Large-scale training on Dolci-Instruct-SFT (~2.15M pairs, 4096-token canvas) proceeds in two stages: standard MDM SFT (1.5 epochs / 25k updates for full canvas; 6 epochs / 100k updates for block diffusion; peak LR $5\times 10^{-6}$, global batch size 128), followed by 4,000 Post-SFT updates with PUMBA (peak LR $2.5\times 10^{-6}$, 200-step linear warmup, cosine decay to 0, fp32 carry storage, and no carry dropout).

## Key Experimental Results

### Main Results
In the controlled TinyGSM study (125M bidirectional transformer trained for 20 epochs, evaluated zero-shot on GSM8K with greedy top-$u$ decoding at $u=2$), progressive unmasking, hidden-state carry, and truncated BPTT compound monotonically. At $W=8$, PUMBA matches the best checkpoint of a same-size autoregressive (AR) model while decoding two tokens per step, and strongly outperforms MDM controls trained for $2\times$ and $8\times$ epochs to match denoiser pass counts.

| Config (TinyGSM → GSM8K, $u=2$) | Forward/Backward Budget | GSM8K Accuracy (%) | Gain vs. MDM |
|---|---|---|---|
| AR (same-size 125M best ckpt) | 1× | 55.3 | +20.5 |
| MDM (standard random masking) | 1× (20 epochs) | 34.8 ± 2.5 | — |
| MDM ×2 epochs | 2× (40 epochs) | 42.6 | +7.8 |
| MDM ×8 epochs | 8× (160 epochs) | 43.6 | +8.8 |
| PU (progressive unmasking only) | 1× | 40.2 ± 0.3 | +5.4 |
| PU + Carry ($W=1$) | 1× | 44.4 | +9.6 |
| PU + Carry ($W=2$) | 2× | 48.7 | +13.9 |
| PU + Carry ($W=4$) | 4× | 52.6 | +17.8 |
| **PUMBA: PU + Carry ($W=8$)** | 8× | **55.6** | **+20.8** |

In LLaDA-8B Post-SFT on Dolci-Instruct-SFT (decoded with Fast-dLLM in 32-token blocks; score is the mean of IFEval 0-shot, GSM8K 8-shot, and MBPP 3-shot), 4,000 steps of PUMBA substantially outperform both Post-SFT MDM controls and doubled SFT budgets in full-canvas and block diffusion settings.

| LLaDA-8B Setting & Config | Training Budget (Post-SFT / Wall-Clock) | Best Mean Score (%) | Gain vs. Departure SFT | NFE Reduction at Matched Score |
|---|---|---|---|---|
| Full-canvas SFT 1.5 epochs (departure) | 25k SFT (9.4 h, 64 H100) | 60.9 | — | — |
| Full-canvas SFT 3 epochs (2× budget) | 50k SFT | 61.6 | +0.7 | Baseline |
| Full-canvas Post-SFT MDM | +4k (1.7 h) | 61.2 | +0.3 | — |
| Full-canvas PU ($u=32$) | +4k (1.8 h) | 62.8 | +1.9 | — |
| **Full-canvas PUMBA ($u=32, W=8$)** | +4k (14.4 h) | **63.5** | **+2.6** | **Up to 22% fewer vs. 3-epoch SFT** |
| Block diffusion SFT 6 epochs (departure) | 100k SFT (48.6 h, 64 B200) | 61.4 | — | — |
| Block diffusion Post-SFT MDM | +4k (3.1 h) | 62.0 | +0.7 | Baseline |
| Block diffusion PU ($u=16$) | +4k (3.0 h) | 62.1 | +0.8 | — |
| Block diffusion PUMBA ($u=16, W=2$) | +4k (5.6 h) | 63.6 | +2.2 | **26% fewer vs. Post-SFT MDM** |
| **Block diffusion PUMBA ($u=4, W=2$)** | +4k | **63.8** | **+2.5** | — |

### Ablation Study
Comparing the continuous carry against three discrete gradient bridges on TinyGSM ($W=2$, fixed initial PUMA schedule) confirms the superiority of continuous state propagation, while the small-$u$ diagnostic sweep directly ties sequence reuse to validation degradation.

| Ablation Config | Key Metric | Note |
|---|---|---|
| Channel: PU + REINFORCE ($W=2$) | Peak GSM8K 41.2% | High-variance score-function gradient yields small gain |
| Channel: PU + Gumbel-Softmax ($W=2$) | Peak GSM8K 42.4% | Relaxed categorical bridge does not beat carry-free 2-step loss |
| Channel: PU + Straight-Through ($W=2$) | Peak GSM8K 44.7% | Discrete gradient estimator trails continuous carry |
| **Channel: PU + Carry ($W=2$)** | **Peak GSM8K 51.2%** | Continuous hidden state leads runner-up by +6.5% |
| Small-$u$ sweep: PU, $u=2$ ($J=231$, 3.6k seqs) | Val completion loss 6.92 | Severe local overfitting (train loss 0.07) |
| Small-$u$ sweep: PU, $u=8$ ($J=57$, 13.7k seqs) | Val completion loss 5.72 | Still trails standard MDM (4.72) |
| Small-$u$ sweep: PU, $u=64$ ($J=7$, 110k seqs) | Val completion loss 4.37 | Overfitting subsides; outperforms MDM (4.72) |
| Small-$u$ sweep: Standard MDM (768k seqs) | Val completion loss 4.72 | Maximum sample diversity, no trajectory alignment |

### Key Findings
- **The three axes compound cleanly, with carry + BPTT driving the largest gains**: On TinyGSM, PU adds +5.4%, adding a detached carry ($W=1$) adds +4.2%, and unrolling BPTT from $W=2$ to $W=8$ adds another +11.2%. Compute-matched MDM ×8 reaches only 43.6%, confirming that cross-step credit assignment rather than extra forward passes drives the improvement.
- **Local overfitting from sequence reuse causes small-$u$ collapse**: In full-canvas LLaDA-8B Post-SFT, $u=1$ visits only 0.6% as many distinct samples as MDM, collapsing scores below 66 at $u \le 2$ (and 47.6 at $u=4$). Enabling the training-time confidence threshold $\tau_{\mathrm{train}}=0.9$ retires easy tokens earlier, lifting $u=4$ by 13.2–13.8 points and $u=8$ by 2.4–5.4 points.
- **Block diffusion naturally buffers against sample-diversity collapse**: Because all 32-token blocks unmask in parallel, each sequence stays in the batch for at most $\lceil 32/u \rceil$ steps instead of $L/u$, reaching 100% sample diversity by $u=32$. Consequently, no $u$ collapses completely under block diffusion, and $u=4, W=2$ attains the highest overall score (63.8%).
- **Scheduled sampling fails under irreversible unmasking**: On TinyGSM, replacing teacher forcing with argmax student forcing degrades accuracy below MDM (34.3%) whenever the mean ground-truth ratio $\bar{\varepsilon} < 0.9$ (dropping to 13.7% at $\bar{\varepsilon}=0.24$), because irreversible wrong commits create context–target contradictions that the continuous carry avoids.

## Highlights & Insights
- **Zero-overhead self-conditioning via trajectory caching**: Because progressive unmasking already computes the predecessor step, caching its hidden state and injecting it via a zero-initialized LayerNorm removes Loopholing's ~30% extra forward-pass cost while enabling smooth Post-SFT warm-starting. This pattern transfers readily to any iterative masked generative model (text, image, or video) during post-training.
- **Rigorous diagnosis of the alignment–learnability trade-off**: Rather than treating the training reveal count $u$ as an opaque hyperparameter, the paper combines inserted-sequence completion loss tracking with the kernel-based $D_{\mathrm{mask}}(t)$ metric to separate sample reuse, noise-level concentration, and objective mismatch into actionable diagnostics.
- **High-leverage Post-SFT recipe**: Once standard MDM SFT saturates (+0.7 points for doubling full-canvas SFT), 4,000 steps of PUMBA Post-SFT deliver over $3\times$ the score gain while cutting inference NFEs by 22%–26%, amortizing the modest post-training cost at deployment time.

## Limitations & Future Work
- **Author-acknowledged limitations**: Local overfitting still forces training $u$ to be much larger than inference $u$, and mitigating it with large trajectory pools incurs heavy memory overhead. Experiments are restricted to confidence-based unmasking policies and teacher-forced rollouts without remasking, and BPTT memory/compute scale linearly with $W$, motivating gradient checkpointing, selective gradient propagation, or adaptive windows.
- **Analytical and empirical gaps**: Theorem 1 bounds excess KL under an idealized setting where training and inference share the same reveal rule and satisfy a PL condition, leaving the practical large-$u$ train / small-$u$ inference regime outside the formal guarantee. Moreover, score gains on LLaDA-8B are not strictly monotonic in $W$ (e.g., $W=2$ dips below $W=1$ at full-canvas $u=32$, and $W=2$ beats $W=4, 8$ at block-diffusion $u=4$), indicating open questions in large-scale optimization dynamics.
- **Concrete next steps**: Pair PUMBA with remasking mechanisms to unlock consistent on-policy student forcing; replace full $L \times d$ per-token carry caches with compact fixed-size working memory for long-context efficiency; and explore lightweight pool-sampling or $\mathcal{L}_{PU+}$ loss reweighting to push stable training to smaller $u$.

## Related Work & Insights
- **vs PUMA (Kim et al., 2026)**: PUMA introduces progressive teacher-forced unmasking with a stage-count curriculum $K$, but passes no continuous state and applies no multi-step gradient propagation; PUMBA adds cached hidden-state carries and truncated BPTT, replaces the stage schedule with a variable-length $(u, \tau)$ rule, and diagnoses small-$u$ local overfitting at 8B scale.
- **vs Loopholing (Jo et al., 2026) / RCD (Hu et al., 2026)**: Both bypass the discrete sampling wall with continuous representations, but train on random masks using an extra self-conditioning pass or a frozen reference model without cross-step BPTT; PUMBA reuses the trajectory predecessor's hidden state to eliminate the auxiliary pass and optimizes the carry through subsequent losses.
- **vs MetaState (Xia et al., 2026) / Relay (Rozonoyer et al., 2026)**: MetaState attaches a fixed-size working memory to a frozen backbone along random reveal orderings; concurrent work Relay also combines policy rollouts with differentiable per-token state and truncated BPTT, but fixes $W=2$ on 1.5B code/math adaptation; PUMBA maps the $(u, W)$ Pareto frontier across full-canvas and block diffusion on general 8B instruction SFT and formalizes the truncation-bias bound.

## Rating
- Novelty: ⭐⭐⭐⭐ Thoughtfully unifies progressive unmasking, hidden-state carry, and truncated BPTT with theory and failure-mode analysis, though individual ingredients build closely on recent work.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans rigorous 125M controlled ablations (discrete bridges, student forcing, mask discrepancy, inserted-sequence diagnostics) through full-parameter 8B full-canvas and block diffusion SFT.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined, and candid about theoretical scope, non-monotonic scaling behaviors, and negative results, backed by thorough appendices.
- Value: ⭐⭐⭐⭐⭐ Delivers a practical 4,000-step Post-SFT recipe that simultaneously improves instruction-following quality and cuts inference NFEs by up to 26%.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Learned Relay Representations for Forward-Thinking Discrete Diffusion Models](learned_relay_representations_for_forward-thinking_discrete_diffusion_models.md)
- [\[ICLR 2027\] Clock Diffusion: Efficient Semi-Autoregressive Continuous Diffusion Language Models](clock_diffusion_efficient_semi-autoregressive_continuous_diffusion_language_mode.md)
- [\[ICLR 2026\] Planner Aware Path Learning in Diffusion Language Models Training](../../ICLR2026/llm_nlp/planner_aware_path_learning_in_diffusion_language_models_training.md)
- [\[ICLR 2027\] Fine-Tuning Diffusion Language Models with Context Selection and Target Weighting](fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin.md)
- [\[ICLR 2027\] Self-Conditioned Flow Map Language Models via Fixed-Point Flows](self-conditioned_flow_map_language_models_via_fixed-point_flows.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] Kalman Delta Networks: Uncertainty-aware Associative Memory
description: >-
  [ICLR 2027][LLM Efficiency][Linear Attention] Formulates linear-attention associative memory as a linear-Gaussian state-space model with scan-parallel diagonal and isotropic Kalman filtering to track memory uncertainty.
tags:
  - ICLR 2027
  - LLM Efficiency
  - Linear Attention
  - State Space Models
  - Kalman Filtering
date: 2026-12-19
content_hash: 690764b7bb7f5ec4
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/kalman_delta_networks_uncertainty-aware_associative_memory/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/kalman_delta_networks_uncertainty-aware_associative_memory/) for clean math rendering, diagrams, and cross-venue search.

# Kalman Delta Networks: Uncertainty-aware Associative Memory

**Conference**: ICLR 2027  
**arXiv**: [2609.07816](https://arxiv.org/abs/2609.07816)  
**Code**: [https://github.com/ngocbh/kalman-delta-networks](https://github.com/ngocbh/kalman-delta-networks)  
**Area**: LLM Efficiency  
**Keywords**: Linear Attention, State Space Models, Kalman Filtering, Associative Memory, Uncertainty Estimation  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/kalman_delta_networks_uncertainty-aware_associative_memory/](https://en.papernotes.org/ICLR2027/llm_efficiency/kalman_delta_networks_uncertainty-aware_associative_memory/)  

## TL;DR
This paper introduces Kalman Delta Networks (KDNs), formulating linear-attention associative memory as a linear-Gaussian state-space model whose memory uncertainty is tracked via scan-parallel diagonal or isotropic Kalman filtering to adaptively set the write gain, outperforming KDA, GDN-2, and Mamba-3 at 750M and 1.3B pretraining scales.

## Background & Motivation
Linear attention compresses token history into a fixed-size recurrent state matrix to enable constant-memory decoding and linear-time long-context inference, turning attention into an online memory-management problem. Delta-rule mixers such as DeltaNet, Gated DeltaNet (GDN), and KDA make edits more selective by predicting the memory through a transition and writing only the key-value residual; their transition is commonly viewed through state-space dynamics, while the residual write is interpreted as an online gradient step on fast-weight memory. However, all of these models predict the write strength $\beta_t$ solely from the current token representation without explicitly tracking uncertainty in the stored associations.

This omission creates a fundamental tension: a large prediction residual might indicate an uncertain or drifted association that should be revised quickly, or it might be a noisy observation attempting to overwrite an association that has been repeatedly confirmed. Without knowing which key directions are well supported and which are stale, a token-only gate cannot balance incorporating new evidence against protecting reliable memory. Meanwhile, while exact Kalman filtering is the optimal recursive estimator under linear-Gaussian assumptions, it requires maintaining a dense $d_k \times d_k$ covariance matrix per head and solving a sequential Riccati recursion that is incompatible with hardware-efficient chunkwise parallel scans.

This paper unifies delta-rule mixers under a linear-Gaussian state-space view of a latent non-stationary key-value map, showing that DeltaNet, Gated DeltaNet, and KDA are fixed-gain special cases that drop covariance tracking in favor of a token-predicted isotropic surrogate. **Core idea: project the exact Kalman posterior onto diagonal or isotropic uncertainty states via online reverse-KL variational inference, pair it with an information-scaling factor to prevent repeated-key overwrite, and execute the resulting Kalman Delta Networks (Diagonal KDN and Isotropic KDN) with a two-stage chunkwise parallel scan.**

## Method

### Overall Architecture
KDN builds directly on the KDA mixer backbone, retaining its channel-wise state transition and chunked memory update while replacing the standalone write gate $\beta_t$ with token-predicted process noise and observation noise. Within each head, the recurrent memory is modeled as a linear-Gaussian state-space system, and uncertainty is propagated via online variational projection to either a diagonal state ($O(d_k)$ per head) or an isotropic scalar ($O(1)$ per head), calibrated by an information-scaling factor that curtails future overwrite. During training and prefill, computation runs in two chunkwise parallel stages: a Möbius associative scan first computes all Kalman gains in logarithmic parallel depth, and a compact-WY memory scan then updates the recurrent state and produces query outputs on tensor cores.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Projections<br/>(q, k, v, decay α, process noise ω, obs. noise r)"] --> B["Linear-Gaussian State-Space Formulation<br/>Unifies transition and residual write as filtering"]
    B --> C["Online Variational Projection<br/>Reverse-KL projection to Diagonal O(d_k) or Isotropic O(1)"]
    C --> D["Information Scaling Against Overwrite<br/>Scales precision increment by μ to protect shared channels"]
    D --> E["Two-Stage Chunkwise Parallel Scan<br/>Möbius gain scan → Compact-WY memory scan"]
    E --> F["Query Readout<br/>o_t = S_t^T q_t"]
```

### Key Designs

**1. Linear-Gaussian State-Space Formulation: Unifying transitions and residual writes with explicit uncertainty**

Prior delta-rule mixers treat forgetting as state-space decay and residual writing as online optimization, leaving no state variable to track confidence in stored bindings. KDN models a latent evolving key-value map $\widetilde{\boldsymbol{S}}_t \in \mathbb{R}^{d_k \times d_v}$ that transitions between tokens via a linear operator $\boldsymbol{D}_t$ plus column-independent Gaussian process noise (covariance $\boldsymbol{\Omega}_t$) capturing semantic drift beyond deterministic decay. Each incoming key-value pair $(\boldsymbol{k}_t, \boldsymbol{v}_t)$ acts as a noisy linear measurement of that map with observation noise variance $r_t$, reflecting how much of the contextual value vector is transient local noise rather than a durable fact.

Under these linear-Gaussian assumptions, exact Kalman filtering naturally preserves the predict-then-correct delta-rule form while deriving the write direction and strength jointly from the predictive covariance $\widehat{\boldsymbol{P}}_t$ and observation noise $r_t$:

$$\widehat{\boldsymbol{P}}_t = \boldsymbol{D}_t \boldsymbol{P}_{t-1} \boldsymbol{D}_t^\intercal + \boldsymbol{\Omega}_t, \qquad \boldsymbol{\kappa}_t = \frac{\widehat{\boldsymbol{P}}_t \boldsymbol{k}_t}{r_t + \boldsymbol{k}_t^\intercal \widehat{\boldsymbol{P}}_t \boldsymbol{k}_t}, \qquad \boldsymbol{S}_t = \widehat{\boldsymbol{S}}_t + \boldsymbol{\kappa}_t \big(\boldsymbol{v}_t - \widehat{\boldsymbol{S}}_t^\intercal \boldsymbol{k}_t\big)^\intercal$$

The Kalman gain $\boldsymbol{\kappa}_t$ automatically grows when a key direction is uncertain and the measurement is reliable (small $r_t$), and shrinks to protect associations already backed by repeated observations. Discarding the covariance recursion and replacing $\widehat{\boldsymbol{P}}_t$ with a token-predicted isotropic surrogate $\widehat{b}_t \boldsymbol{I}$ collapses $\boldsymbol{\kappa}_t$ to $\beta_t \boldsymbol{k}_t$, recovering DeltaNet ($\boldsymbol{D}_t = \boldsymbol{I}$), Gated DeltaNet ($\boldsymbol{D}_t = \alpha_t \boldsymbol{I}$), and KDA ($\boldsymbol{D}_t = \operatorname{diag}(\boldsymbol{\alpha}_t)$) as fixed-gain special cases.

**2. Online Variational Projection: Compressing the dense Riccati covariance into diagonal or isotropic state**

Even starting from a diagonal prior, the exact Kalman posterior covariance $\boldsymbol{P}_t^\star = (\widehat{\boldsymbol{P}}_t^{-1} + \boldsymbol{k}_t \boldsymbol{k}_t^\intercal / r_t)^{-1}$ immediately becomes dense, preventing parallel scans and requiring $O(d_k^2)$ state per head. Diagonal KDN restricts the tracked covariance, transition, and process noise to diagonal matrices so the prediction step stays diagonal ($\widehat{\boldsymbol{p}}_t = \boldsymbol{\alpha}_t^2 \odot \boldsymbol{p}_{t-1} + \boldsymbol{\omega}_t$) and yields an exact gain conditional on that prior. After observing the token, it projects the dense posterior back onto the mean-field diagonal Gaussian family by minimizing reverse KL divergence. The authors show this yields a unique closed-form update that preserves the exact one-step posterior mean $\boldsymbol{S}_t = \boldsymbol{S}_t^\star$ while updating each channel's variance independently:

$$p_{t,i} = \left(\widehat{p}_{t,i}^{-1} + \frac{k_{t,i}^2}{r_t}\right)^{-1} = \frac{\widehat{p}_{t,i}}{1 + u_{t,i}\widehat{p}_{t,i}}, \qquad u_{t,i} = \frac{k_{t,i}^2}{r_t}$$

For minimal auxiliary state matching KDA's scalar-gated structure, Isotropic KDN further compresses the covariance to a single scalar per head ($\boldsymbol{P}_t = b_t \boldsymbol{I}$). Because channel-wise decay breaks isotropy, it applies a Frobenius trace projection after prediction using $a_t = \frac{1}{d_k}\sum_i \alpha_{t,i}^2$ to obtain $\widehat{b}_t = a_t b_{t-1} + \omega_t$ and scalar write strength $\beta_t = \widehat{b}_t / (r_t + \widehat{b}_t \|\boldsymbol{k}_t\|_2^2)$, followed by reverse-KL projection after conditioning that retains the harmonic mean of the posterior eigenvalues. Thus Diagonal and Isotropic KDN require only $O(d_k)$ and $O(1)$ auxiliary state per head, respectively.

**3. Information Scaling Against Overwrite: Correcting diagonal dilution and excessive rewrites**

Projecting away off-diagonal covariance correlations causes Diagonal KDN to overestimate residual uncertainty along previously observed key directions. Specifically, for a normalized key spread evenly across $m$ active channels ($k_i^2 = 1/m$), the exact posterior directional variance is $rp/(r+p)$, whereas the unscaled diagonal projection retains $mrp/(mr+p)$. Consequently, the effective write strength $\beta_t^{\mathrm{eff}} = \boldsymbol{k}_t^\intercal \boldsymbol{\kappa}_t$ remains near 1 even when similar keys recur, causing repeated overwrites (empirically averaging 0.943 at $\mu=1$ after 50B-token training at 750M).

To fix this pathology, KDN scales the post-write precision increment by a constant factor $\mu > 0$, setting $\boldsymbol{u}_t = (\mu / r_t)\boldsymbol{k}_t \odot \boldsymbol{k}_t$. Because $\boldsymbol{\kappa}_t$ is computed from $\widehat{\boldsymbol{p}}_t$ before $\boldsymbol{p}_t$ is updated, increasing $\mu$ leaves the current write unchanged ($\partial \boldsymbol{\kappa}_t / \partial \mu_t = \boldsymbol{0}$) while monotonically reducing future effective writes on shared channels ($\partial \beta_{t+1}^{\mathrm{eff}} / \partial \mu_t \le 0$). Setting $\mu = d_k$ exactly offsets the $1/d_k$ dilution for dense normalized keys, lowering the trained mean $\beta^{\mathrm{eff}}$ to 0.826 and substantially improving perplexity and retrieval.

**4. Two-Stage Chunkwise Parallel Scan: Möbius gain scan followed by compact-WY memory scan**

Both the diagonal and isotropic variance recurrences are Möbius (fractional linear) maps. Writing $p_{t,i} = n_{t,i} / d_{t,i}$ in homogeneous coordinates turns composition into $2 \times 2$ matrix multiplication:

$$\begin{bmatrix} n_{t,i} \\ d_{t,i} \end{bmatrix} = \begin{bmatrix} \alpha_{t,i}^2 & \omega_{t,i} \\ u_{t,i}\alpha_{t,i}^2 & 1 + u_{t,i}\omega_{t,i} \end{bmatrix} \begin{bmatrix} n_{t-1,i} \\ d_{t-1,i} \end{bmatrix}$$

This enables an associative scan with logarithmic parallel depth. In the chunkwise implementation, stage one partitions the sequence into gain chunks ($C_g = 256$), reduces per-chunk $2\times 2$ summaries, propagates exclusive chunk carries, and replays all chunks in parallel to emit $\boldsymbol{\kappa}_t$ (renormalizing each matrix/vector by its max magnitude in fp32 to avoid overflow when $\omega_{t,i}$ is tiny). Once all gains are materialized, stage two reduces to an input-only asymmetric two-key delta rule with write direction $\boldsymbol{\kappa}_t$ and erase direction $\boldsymbol{k}_t$, executed on tensor cores in bf16 using a compact-WY chunkwise kernel ($C_m \in \{32, 64\}$) matching KDA and GDN-2.

### Loss & Training
All models are pretrained from scratch on FineWeb-Edu with standard causal language modeling cross-entropy under matched non-embedding parameter counts (within 0.03%) and matched recurrent state sizes: 750M parameters on 50B tokens (16 layers, $d_{\mathrm{model}}=2048$, 16 heads of dim 128) and 1.3B parameters on 100B tokens (18 layers, $d_{\mathrm{model}}=2304$, 18 heads of dim 128). At 1.3B, hybrid architectures alternate 9 recurrent layers with 9 sliding-window attention (SWA) layers using a 2K window. Training follows the GDN-2 recipe: AdamW with peak LR $4\times 10^{-4}$, $\beta=(0.9, 0.95)$, weight decay 0.1, gradient clipping 1.0, cosine decay with 1% warmup, 0.5M-token global batch size, and 4K context length. KDN enforces $r_{\min}=0.01$, initializes the diagonal process-noise projection $\boldsymbol{W}_\omega = \boldsymbol{0}$ for isotropic startup, learns a per-head scalar initial covariance $c_{0,h} > 0$, and fixes $\mu = d_k$ across main experiments.

## Key Experimental Results

### Main Results
The table below summarizes language modeling perplexity (WikiText, LAMBADA), six-task zero-shot commonsense accuracy mean (LAMBADA, PIQA, HellaSwag, WinoGrande, ARC-e, ARC-c), and six-task real-world retrieval accuracy mean at 1.3B (SWDE, SQuAD, FDA, TriviaQA, NQ, DROP, truncated to 2K tokens).

| Scale & Backbone | Model | Wiki. PPL ↓ | LMB. PPL ↓ | 6-Task Zero-Shot Avg. (%) ↑ | Real-World Retrieval Avg. (%) ↑ |
|------------------|-------|-------------|------------|-----------------------------|---------------------------------|
| 750M / 50B Recurrent | DeltaNet | 19.78 | 20.17 | 51.10 | - |
| 750M / 50B Recurrent | Gated DeltaNet | 19.50 | 18.08 | 52.71 | - |
| 750M / 50B Recurrent | GKA | 19.47 | 18.26 | 53.02 | - |
| 750M / 50B Recurrent | KDA | 18.85 | 15.06 | 53.87 | - |
| 750M / 50B Recurrent | Preconditioned KDA | 18.77 | 15.07 | 54.85 | - |
| 750M / 50B Recurrent | Mamba-3 (MIMO) | 18.99 | 15.67 | 54.39 | - |
| 750M / 50B Recurrent | GDN-2 | 21.20 | 17.88 | 51.45 | - |
| 750M / 50B Recurrent | **Isotropic KDN** | **18.42** | 14.68 | 54.41 | - |
| 750M / 50B Recurrent | **Diagonal KDN** | 18.64 | **14.15** | **54.97** | - |
| 1.3B / 100B Recurrent | KDA | 15.40 | 10.09 | 60.28 | 33.76 |
| 1.3B / 100B Recurrent | Mamba-3 (MIMO) | 15.63 | 10.49 | 59.85 | 32.23 |
| 1.3B / 100B Recurrent | GDN-2 | 16.15 | 11.29 | 58.51 | 32.09 |
| 1.3B / 100B Recurrent | **Isotropic KDN** | 15.30 | 9.98 | 60.35 | 33.40 |
| 1.3B / 100B Recurrent | **Diagonal KDN** | **15.04** | **9.75** | **60.45** | **34.86** |
| 1.3B / 100B Hybrid (2K SWA) | Transformer (2K SWA) | 16.67 | 13.10 | 56.23 | 40.02 |
| 1.3B / 100B Hybrid (2K SWA) | KDA ++ SWA | 15.08 | 10.81 | 59.94 | 45.09 |
| 1.3B / 100B Hybrid (2K SWA) | Mamba-3 (MIMO) ++ SWA | 15.33 | 10.96 | 59.28 | 44.76 |
| 1.3B / 100B Hybrid (2K SWA) | **Isotropic KDN ++ SWA** | **14.98** | 10.90 | 59.38 | **45.94** |
| 1.3B / 100B Hybrid (2K SWA) | **Diagonal KDN ++ SWA** | 15.10 | **10.41** | **60.11** | 45.55 |

On RULER synthetic needle-in-a-haystack (NIAH) benchmarks, Diagonal KDN achieves the highest 14-cell aggregate among recurrent-only models at both scales (70.3% vs. KDA's 62.1% at 750M). At 1.3B recurrent-only, Diagonal KDN opens particularly wide margins on the harder S-NIAH-3 (96.4% / 88.6% / 48.6% at 1K/2K/4K vs. KDA's 92.6% / 77.2% / 43.2%) and multi-key MK-NIAH-1 (62.2% / 47.4% / 33.8% vs. KDA's 47.4% / 38.8% / 26.6%).

### Ablation Study
The table below consolidates the uncertainty-propagation ablation (Table 4) and information-scale $\mu$ sweep (Table 5) at 750M / 50B:

| Config | Wiki. PPL ↓ | LMB. PPL ↓ | 6-Task Avg. (%) ↑ | RULER NIAH Avg. (%) ↑ | Note |
|--------|-------------|------------|-------------------|-----------------------|------|
| KDA | 18.85 | 15.06 | 53.87 | 62.1 | baseline without uncertainty propagation |
| Isotropic KDN ($\mu=d_k$) | **18.42** | 14.68 | 54.41 | 62.4 | 1 scalar per head; beats KDA on all 4 metrics |
| Diagonal KDN ($\mu=d_k$) | 18.64 | **14.15** | **54.97** | **70.3** | full model; strong NIAH gain |
| Diagonal KDN (no carry) | 18.74 | 14.32 | 54.50 | 66.9 | drops history term ($\widehat{\boldsymbol{p}}_t=\boldsymbol{\omega}_t$); degrades all 4 metrics |
| Diagonal KDN (sigmoid gate) | 18.73 | 14.61 | 54.58 | 63.7 | GDN-2-style channel gate; -6.6 pts on NIAH |
| Diagonal KDN ($\mu=1$) | 18.69 | 15.51 | 54.12 | - | uncalibrated diagonal dilution causes overwrite |
| Diagonal KDN ($\mu=\sqrt{d_k}$) | 18.93 | 15.10 | 54.20 | - | insufficient future-write protection |
| Diagonal KDN ($\mu=4d_k$) | 18.97 | 13.91 | 54.92 | - | best LMB PPL but worse WikiText PPL |
| Diagonal KDN (Learned $\mu$) | 18.51 | 14.68 | 54.62 | - | slightly better Wiki. but trails fixed $\mu=d_k$ on LMB & Avg. |

### Key Findings
- **Gains stem from propagated uncertainty rather than gate parameterization**: Removing the historical carry (`no carry`) drops Diagonal KDN's WikiText perplexity and six-task average down to match a plain sigmoid channel gate, while RULER NIAH falls from 70.3% to 66.9% (and 63.7% for the sigmoid gate). This confirms that accumulating evidence across time is the primary driver of improvement.
- **Information scaling at $\mu=d_k$ is essential for balancing protection and plasticity**: At $\mu=1$, uncalibrated diagonal projection drives effective writes toward 1 and worsens LAMBADA perplexity to 15.51; $\mu=d_k$ gives the best trade-off across perplexity and downstream accuracy. Fixing $r_t=1$ or both $r_t, \boldsymbol{\omega}_t=1$ at $\mu=1$ yields mixed results and does not reliably improve short-context quality.
- **Stable 8x length extrapolation and strong training throughput**: Evaluating 1.3B recurrent-only models trained at 4K up to 32K on WikiText, Diagonal KDN achieves the lowest perplexity at every length (improving from 15.04 at 4K to 14.67 at 32K), with Isotropic KDN second throughout. On a single H200 (750M, 32K tokens/step), full-model training throughput for Isotropic KDN reaches 65.9K tok/s at 4K with 72 GiB peak memory (8K), outperforming KDA (64.3K tok/s, 74 GiB); Diagonal KDN runs at 52.6K tok/s (4K, ~0.90x GDN-2) with 102 GiB memory, roughly 9x faster than KLA (5.8K tok/s, 129 GiB).

## Highlights & Insights
- **Principled state-space unification of delta rules and SSMs**: Rather than heuristically combining forgetting gates and residual writes, modeling associative memory as a drifting linear-Gaussian dynamical system naturally derives the Kalman gain as the principled write rule and unifies DeltaNet, GDN, and KDA as fixed-gain special cases.
- **Mean-preserving reverse-KL projection with Möbius scan compatibility**: The online mean-field reverse-KL projection preserves the exact one-step Kalman posterior mean while reducing the covariance recursion to independent $2\times 2$ matrix multiplications, enabling a clean two-stage scan that runs the heavy memory update on bf16 tensor cores instead of falling back to slow per-entry fp32 scans like KLA.
- **Diagnosis of diagonal overwrite and decoupled protection**: Identifying how diagonalization inflates directional variance for dense keys and fixing it via $\mu$-scaling—which leaves the current write untouched while damping future writes on shared channels—is a clean insight transferable to other diagonal-preconditioned online memory or fast-weight optimizers.

## Limitations & Future Work
- **Approximation gap to full Kalman Associative Memory**: As the authors note, diagonal and isotropic covariances discard off-diagonal key correlations needed to protect arbitrary rotated subspaces, leaving a gap relative to exact dense Riccati filtering.
- **Lack of rotational state transitions**: State evolution is currently restricted to positive diagonal decay $\operatorname{diag}(\boldsymbol{\alpha}_t)$ rather than incorporating Mamba-3-style damped rotations; making richer complex/rotational transitions scan-efficient with uncertainty tracking remains open.
- **Scale, hybrid ratios, and memory overhead**: Pretraining is evaluated up to 1.3B / 100B tokens using GDN-2's fixed 1:1 recurrent-to-SWA hybrid ratio without tuning layer allocation; moreover, Diagonal KDN incurs higher peak memory (102 GiB vs. 72 GiB for Isotropic KDN at 8K) and slight throughput decay at 32K (45.1K tok/s), motivating tighter kernel fusion.

## Related Work & Insights
- **vs KDA / GDN-2**: Both introduce channel-wise forgetting or decoupled erase/write directions but predict write strength solely from the current token; KDN keeps the same backbone while propagating explicit uncertainty with $O(1)$ or $O(d_k)$ auxiliary state, delivering consistent gains in perplexity and retrieval.
- **vs Preconditioned DeltaNet / KDA**: Inverse-Gram preconditioning turns DeltaNet into an online least-squares solver corresponding to the static, fixed-noise limit of Kalman Associative Memory, while its practical diagonal variant still uses a separate token-predicted gate; KDN propagates covariance through learned stochastic dynamics and derives the gain directly from uncertainty and observation noise.
- **vs Gated KalmaNet (GKA)**: GKA also interprets delta-rule models as Kalman filters, but assumes static memory without additive process noise and relies on exponential forgetting plus adaptive ridge regression, requiring a $d_k \times d_k$ Gram state per head and iterative Chebyshev solves; KDN models drift via additive process noise and avoids linear solves via associative scans.
- **vs Kalman Linear Attention (KLA)**: KLA filters every Mamba state entry independently under time-invariant OU dynamics, forcing an fp32 per-entry Möbius scan that cannot use tensor cores (<0.1x KDA throughput at 750M); KDN shares key-space uncertainty across value channels and outperforms KLA across perplexity, zero-shot accuracy, and NIAH in matched 220M experiments.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly unifies delta-rule linear attention with linear-Gaussian state-space filtering and closes the loop with mean-preserving variational scans and overwrite calibration.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous parameter- and state-matched evaluation across 750M/1.3B recurrent and hybrid backbones, synthetic and real-world retrieval, 8x length extrapolation, ablations, and H200 throughput.
- Writing Quality: ⭐⭐⭐⭐⭐ Sharp motivation, restrained and transparent math, and thorough appendix comparisons against KLA and GKA.
- Value: ⭐⭐⭐⭐⭐ Isotropic KDN beats KDA at lower memory and higher throughput, while Diagonal KDN substantially strengthens long-context retrieval for efficient linear-attention architectures.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Q-Delta: Beyond Key–Value Associative State Evolution](../../ICML2026/llm_efficiency/q-delta_beyond_key-value_associative_state_evolution.md)
- [\[ICLR 2027\] Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration](integral_deltanet_improved_linear_attention_with_adaptive_memory_integration.md)
- [\[ICLR 2027\] MSA: Memory Sparse Attention for Efficient End-to-End Memory Model Scaling to 100M Tokens](msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100.md)
- [\[ICLR 2027\] History Replays Itself: Unleashing Long-Context Capability in Linear Attention](history_replays_itself_unleashing_long-context_capability_in_linear_attention.md)
- [\[ICLR 2027\] LT2: Linear-Time Looped Transformers](lt2_linear-time_looped_transformers.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] Continuous Diffusion Scales Competitively with Discrete Diffusion for Language
description: >-
  [NeurIPS 2026][LLM (Other)][continuous diffusion] This paper revisits likelihood-based continuous diffusion language models and introduces RePlaid by aligning the architecture with modern discrete diffusion baselines, proving that continuous diffusion scales on par with discrete diffusion and establishes a new state of the art among continuous models.
tags:
  - "NeurIPS 2026"
  - "LLM (Other)"
  - "continuous diffusion"
  - "discrete diffusion"
  - "scaling laws"
  - "variational inference"
  - "language generation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/continuous_diffusion_scales_competitively_with_discrete_diffusion_for_language/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/continuous_diffusion_scales_competitively_with_discrete_diffusion_for_language/) for clean math rendering, diagrams, and cross-venue search.

# Continuous Diffusion Scales Competitively with Discrete Diffusion for Language

**Conference**: NeurIPS 2026  
**arXiv**: [2605.18530](https://arxiv.org/abs/2605.18530)  
**Code**: [https://github.com/NVlabs/RePlaid](https://github.com/NVlabs/RePlaid)  
**Area**: LLM (Other)  
**Keywords**: continuous diffusion, discrete diffusion, scaling laws, variational inference, language generation  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/continuous_diffusion_scales_competitively_with_discrete_diffusion_for_language/](https://en.papernotes.org/NeurIPS2026/llm_nlp/continuous_diffusion_scales_competitively_with_discrete_diffusion_for_language/)  

## TL;DR
This paper revisits likelihood-based continuous diffusion language models and introduces RePlaid by aligning the architecture with modern discrete diffusion baselines, proving that continuous diffusion scales on par with discrete diffusion and establishes a new state of the art among continuous models.

## Background & Motivation
Diffusion models have emerged as an intriguing generative paradigm for language modeling, increasingly rivaling autoregressive (AR) models across scale and empirical benchmarks. However, the recent literature has been predominantly dominated by discrete diffusion language models (DLMs) operating directly on discrete tokens via absorbing or uniform transition kernels (such as MDLM and Duo). In contrast, continuous diffusion models remain profoundly attractive because their smooth, continuous latent space naturally facilitates structured steering and semantic editing. Furthermore, continuous models can seamlessly leverage mature numerical ordinary differential equation (ODE) solvers and fast single-step trajectory distillation techniques, unlocking favorable trade-offs between sampling compute and generation fidelity.

Despite these unique theoretical merits, continuous diffusion has long been hindered by a widely perceived scalability handicap. Landmark empirical evaluations from earlier studies, notably the original Plaid study, reported that continuous diffusion required a staggering 64x compute overhead compared to autoregressive models to match validation likelihood. This substantial disparity has frequently been cited as evidence of the inherent unscalability of continuous diffusion for language. This creates a critical tension: is the performance gap an unavoidable mathematical limitation born from mapping discrete language tokens into continuous space, or is it merely an artifact of outdated Transformer backbones, suboptimal hyperparameters, and misaligned scaling protocols compared to modern discrete baselines?

This work resolves this question by thoroughly modernizing the likelihood-based continuous diffusion framework under standard scaling law protocols. **Core idea: by fully aligning the Transformer architecture of continuous diffusion with modern discrete DLMs and training strictly via the evidence lower bound (NELBO), continuous diffusion narrows its compute gap to autoregressive models from 64x down to 20x, scaling competitively with discrete diffusion and outperforming state-of-the-art discrete baselines in the over-trained regime.**

## Method

### Overall Architecture
RePlaid inherits the core variational diffusion model (VDM) and Plaid likelihood formulation while thoroughly modernizing the underlying network components and numerical precision to match modern discrete DLMs like MDLM. Input discrete token sequences are mapped into a low-dimensional embedding space constrained to the unit Euclidean sphere, upon which a variance-preserving (VP) continuous Gaussian diffusion process is defined. The denoising backbone utilizes a Diffusion Transformer (DiT) architecture equipped with bidirectional attention and AdaLN-Zero conditioning to predict clean token probabilities, which are reparameterized into predicted clean embeddings to optimize the Negative Evidence Lower Bound (NELBO).

The end-to-end workflow of RePlaid is illustrated below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Discrete Token Sequence x<br/>Input token sequence"] --> B["Low-Dimensional Embedding and Forward Noising<br/>Map to unit sphere with VP Gaussian noise"]
    B --> C["Self-Conditioning Loop Enhancement<br/>25% training batches run unguided forward pass for clean estimate"]
    C --> D["Aligned DiT Denoising Backbone<br/>AdaLN-Zero modulation + bidirectional self-attention"]
    D --> E["Multi-Task NELBO Objective Optimization<br/>Prior matching + reconstruction loss + continuous diffusion MSE"]
    E --> F["Variance-Minimizing Noise Schedule<br/>Provably induces linear information decay and flat diffusion loss"]
```

### Key Designs

**1. Low-Dimensional Embedding and Forward Noising: slashing projection complexity while regularizing latent geometry**
When scaling continuous diffusion to large vocabularies (e.g., LLaMA or GPT-2 vocabularies where $V \approx 32\text{k} \sim 50\text{k}$), diffusing directly in high-dimensional or one-hot representations introduces enormous computational overhead in linear projection layers. RePlaid uses a low-dimensional learnable embedding matrix $\mathbf{E} \in \mathbb{R}^{V \times d_e}$ with $d_e = 16$, where every row is strictly normalized to unit Euclidean length. Given a token sequence $\mathbf{x} \in [V]^L$, the clean embedding is $\mathbf{e} = \mathbf{x}\mathbf{E} \in \mathbb{R}^{L \times d_e}$. The forward process injects variance-preserving Gaussian noise:
$$q(\mathbf{z}_t \mid \mathbf{x}) = \mathcal{N}(\alpha_t \mathbf{e}, \sigma_t^2 \mathbf{I}), \quad \alpha_t^2 + \sigma_t^2 = 1, \quad t \in [0, 1]$$
with signal-to-noise ratio $\text{SNR}(t) := \alpha_t^2 / \sigma_t^2$. By operating on $d_e = 16$ rather than large vocabulary one-hot vectors, RePlaid reduces the initial token-to-hidden FLOPs by roughly 50x, while unit-norm spherical regularization prevents arbitrary latent expansion.

**2. Self-Conditioning Loop Enhancement: stabilizing multi-step generation at negligible cost**
To accelerate training convergence and improve multi-step sampling coherence, RePlaid integrates self-conditioning. During training, for 25% of each minibatch, the network first executes a gradient-free forward pass with zeroed conditioning to obtain an initial token prediction $\hat{\mathbf{x}}^{\text{sc}} \leftarrow \mathbf{x}_\theta(\mathbf{z}_t, \gamma_t, \mathbf{0})$ and corresponding clean embedding estimate $\hat{\mathbf{e}}_{\text{sc}} = \hat{\mathbf{x}}^{\text{sc}}\mathbf{E}$. This estimate is then provided as additional conditioning input to the model for the actual loss-generating forward pass $\hat{\mathbf{x}} \leftarrow \mathbf{x}_\theta(\mathbf{z}_t, \gamma_t, \hat{\mathbf{e}}_{\text{sc}})$. During validation and inference, this self-conditioning mechanism is activated across 100% of the steps, allowing the model to condition its step-wise denoising trajectory on its own historical clean-data predictions, effectively curbing trajectory compounding errors.

**3. Aligned DiT Denoising Backbone: standardizing capacity and numerical precision**
Original continuous DLMs like Plaid suffered from older Transformer designs and FP32 numerical bottlenecks that confounded true scalability. RePlaid adopts the Diffusion Transformer (DiT) architecture used by modern discrete DLMs (MDLM and Duo), including bidirectional attention, Rotary Position Embeddings (RoPE), LayerNorm, MLP biases, GELU(tanh) activation functions, and AdaLN-Zero conditioning with learnable residual gating. Moreover, original Plaid computed final logit heads in FP32 due to output prior density interactions; RePlaid removes this precision confounder, placing the final logit projections into bfloat16 while preserving float64 exclusively inside the small noise-schedule module to guarantee mathematical stability and strict monotonicity.

**4. Multi-Task NELBO Objective Optimization: maintaining a rigorous likelihood upper bound**
Unlike concurrent continuous diffusion models that abandon variational bounds in favor of heuristic cross-entropy (CE) or flow-matching surrogates, RePlaid strictly optimizes the Negative Evidence Lower Bound (NELBO) through categorical reparameterization $\mathbf{e}_\theta(\mathbf{z}_t, t) := \mathbf{x}_\theta(\mathbf{z}_t, t)\mathbf{E}$. The loss is mathematically partitioned into three clean terms:
$$\mathcal{L}_{\text{NELBO}}(\mathbf{x}) = \text{KL}(q(\mathbf{z}_1 \mid \mathbf{x}) \parallel p(\mathbf{z}_1)) + \mathbb{E}_{\mathbf{z}_0 \sim q(\mathbf{z}_0 \mid \mathbf{x})}\left[\sum_{l=1}^L -\log \langle \mathbf{x}_\theta^l(\mathbf{z}_0, 0), \mathbf{x}^l \rangle \right] - \frac{1}{2} \mathbb{E}_{t, \mathbf{z}_t}\left[\text{SNR}'(t) \|\mathbf{e}_\theta(\mathbf{z}_t, t) - \mathbf{e}\|^2\right]$$
In practice, each batch adaptively splits samples into reconstruction at $t=0$ and continuous diffusion at $t \in (0, 1)$ according to running Monte-Carlo loss standard deviations. This avoids the excessive separative repulsion that discriminative cross-entropy exerts on embeddings, preserving a compact, low-rank latent geometry.

**5. Variance-Minimizing Noise Schedule: naturally recovering linear information decay**
RePlaid models the noise schedule via scalar endpoints $\gamma_0, \gamma_1$ and a monotonic multi-layer perceptron $\tilde{\gamma}(t)$. While endpoints minimize the diffusion loss directly, the interior shape is updated via custom gradient hooks specifically designed to minimize the Monte-Carlo variance $\text{Var}_t[\ell_{\theta, \gamma}(t)]$. We theoretically prove that minimizing this variance yields a perfectly constant per-timestep diffusion loss $\ell_{\theta, \gamma^*}(t) \equiv \kappa$. Applying the I-MMSE identity under a Bayes-optimal denoiser shows that mutual information $I(\mathbf{e}; \mathbf{z}_t)$ decays strictly linearly over time $t$, causing per-timestep cross-entropy $\text{CE}(t)$ to increase near-linearly. Denoising difficulty is thus distributed evenly across all timesteps without needing any handcrafted heuristic time-reparameterization.

### Loss & Training
Training optimizes the sequence-level NELBO using AdamW over batch size 256 and sequence length 2048. For scaling experiments, the transformer backbone uses an initial learning rate of $2 \times 10^{-4}$ decayed via cosine schedule to $2 \times 10^{-5}$ with weight decay 0.1. Crucially, the low-dimensional embedding matrix $\mathbf{E}$ and the monotonic schedule MLP utilize an elevated learning rate of $1 \times 10^{-2}$ without weight decay, which is vital for enabling rapid convergence of the low-rank semantic embedding manifold during early training steps.

## Key Experimental Results

### Main Results
Following standard diffusion language model benchmarks, test perplexities (computed via the rigorous NELBO upper bound) are evaluated on OpenWebText (OWT, sequence length 1024) and One Billion Word (LM1B, sequence length 128) across training milestones.

| Dataset | Model Category | Model Name | Self-Cond. (s.c.) | PPL (250K steps) | PPL (1M steps) |
|---|---|---|:---:|:---:|:---:|
| OWT | Autoregressive (AR) | Transformer | - | 17.8 | 17.5 |
| OWT | Discrete Diffusion (Mask) | MDLM (low var.) | - | 25.0 | 23.1 |
| OWT | Discrete Diffusion (Uniform) | Duo | - | 27.1 | 25.2 |
| OWT | Continuous Diffusion | LangFlow | ✗ | - | 38.4 |
| OWT | Continuous Diffusion | LangFlow | ✓ | - | 32.2 |
| OWT | Continuous Diffusion | Plaid (original) | ✗ | 27.5 | 25.7 |
| OWT | Continuous Diffusion | Plaid (original) | ✓ | 25.4 | 24.4 |
| OWT | Continuous Diffusion | **RePlaid (Ours)** | ✗ | 26.8 | 23.6 |
| OWT | Continuous Diffusion | **RePlaid (Ours)** | ✓ | **24.9** | **22.1** |
| LM1B | Discrete Diffusion (Mask) | MDLM (low var.) | - | - | 30.8 |
| LM1B | Discrete Diffusion (Uniform) | Duo | - | - | 33.7 |
| LM1B | Continuous Diffusion | **RePlaid (Ours)** | ✓ | - | **31.6** |

### Ablation Study
Component-wise ablations are conducted on OpenWebText at the 0.1B parameter scale (1M steps) with self-conditioning enabled to quantify the source of the performance gains:

| Config | OWT Test PPL | Degradation ($\Delta$) | Empirical Analysis & Key Takeaway |
|---|:---:|:---:|---|
| **RePlaid (s.c.) full model** | **22.1** | - | Complete design establishing new continuous DLM SOTA |
| w/o output prior | 22.5 | +0.4 | Absence of closed-form Gaussian log-density slightly degrades logit focus |
| w/o self-conditioning | 23.6 | +1.5 | Omitting historical clean estimates hurts denoising trajectory consistency |
| w/o learnable noise schedule | 24.4 | +2.3 | Flat schedule fails to uniformize per-timestep information decay |
| w/o learnable embeddings | 39.4 | +17.3 | Freezing embeddings to random vectors completely destroys low-rank geometry |

### Key Findings
- **Learning embedding geometry drives the largest gain**: Freezing token embeddings to random vectors collapses the PPL bound from 22.1 to 39.4, demonstrating that learning a structured, low-rank semantic manifold in continuous space is the single most critical factor for continuous language diffusion.
- **Unified IsoFLOP scaling rivals discrete models**: Through controlled IsoFLOP analysis across compute budgets up to $10^{20}$ FLOPs, RePlaid (s.c.) exhibits a power-law scaling curve requiring only 20x the compute of AR baselines to achieve matching loss—substantially better than the 64x previously claimed by Plaid and outperforming the discrete baseline Duo (22x).
- **Dominance in the over-trained regime**: When models are trained beyond compute-optimal budgets (over-training) to optimize small models for high-throughput inference, RePlaid (s.c.) steadily overtakes MDLM. For a given non-embedding parameter budget, RePlaid trained for 3.1x optimal compute matches the loss of MDLM trained for 6.9x optimal compute.
- **Superior few-step ODE integration**: In deterministic probability-flow ODE sampling without temperature, high-order solvers like DPM-Solver++(2M) dramatically outperform first-order DDIM and stochastic DDPM at small sampling budgets ($T < 32$), demonstrating the acceleration potential unique to continuous diffusion.

## Highlights & Insights
- **The mathematical beauty of ELBO over CE**: Adding an auxiliary cross-entropy loss to the continuous diffusion NELBO disperses token embeddings across dimensions and degrades PPL from 22.1 to 26.1. Pure ELBO-based training acts as an intrinsic regularizer, maintaining an elegant, low-rank manifold where words cluster naturally by syntactic role (POS).
- **Schedule variance minimization linearizes information decay**: By connecting the variance minimization of the diffusion loss with the I-MMSE relationship, this work shows that optimizing schedule shape automatically flattens per-step diffusion loss and yields linear mutual information decay $I(\mathbf{e}; \mathbf{z}_t) = I(\mathbf{e}; \mathbf{z}_0) - \kappa t$, removing the need for ad-hoc time reparameterizations.
- **Shattering the continuous vs. discrete divide**: By matching architectures and training protocols, the paper definitively refutes the prevailing dogma that continuous diffusion is intrinsically unscalable for language, opening up new avenues for continuous ODE sampling and trajectory distillation in LLMs.

## Limitations & Future Work
- **Residual compute gap with autoregressive models**: Although the compute overhead compared to autoregressive models is reduced from 64x to 20x, a non-negligible efficiency gap still remains for likelihood matching. Validating whether this competitive scaling trend holds at multi-billion parameter scales remains an open challenge.
- **Sampling entropy collapse in high-step self-conditioning**: When sampling unconditionally with self-conditioning at very large step counts ($T \ge 512$), the compounding feedback loop tends to over-sharpen output distributions, depressing unigram entropy and causing a drop in MAUVE diversity scores.
- **Contextual sequence encoders**: RePlaid currently maps tokens independently to static embeddings; extending this framework to sequence-level contextualized encoders represents a promising frontier to further improve compression and likelihood.

## Related Work & Insights
- **vs Plaid**: Original Plaid pioneered likelihood-based continuous language diffusion with unit-norm embeddings, but utilized an older Transformer backbone and non-standard scaling setups, resulting in a reported 64x compute gap. RePlaid updates the DiT backbone and hyperparameter schedules, narrowing the compute gap to 20x and improving OWT PPL from 24.4 to 22.1.
- **vs MDLM / Duo**: MDLM and Duo represent state-of-the-art discrete diffusion models using masking and uniform transition matrices. While MDLM retains a modest compute advantage at compute-optimal frontiers (14x vs. 20x), RePlaid requires 1.8x fewer parameters and surpasses both Duo in likelihood and MDLM in the over-trained regime.
- **vs FLM / LangFlow**: Recent continuous models such as FLM and LangFlow replace the ELBO with heuristic cross-entropy or flow matching, often requiring fixed one-hot embeddings or sensitive ODE approximations. RePlaid proves that optimizing the true NELBO with learnable low-dimensional embeddings yields strictly better likelihoods and cleaner theoretical properties.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Re-evaluates continuous diffusion through a modern lens, disproving an established misconception and providing a rigorous mathematical link between variance minimization and linear information decay.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous IsoFLOP scaling law derivations, full ablation analyses, multiple ODE samplers, and multi-metric quality-diversity evaluation.
- Writing Quality: ⭐⭐⭐⭐⭐ Extremely lucid, self-contained mathematical derivations, clearly stated motivations, and impeccable empirical execution.
- Value: ⭐⭐⭐⭐⭐ Revitalizes interest in continuous diffusion for NLP, establishing it as a scalable, mathematically principled, and distillation-friendly alternative to discrete diffusion.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] LangFlow: Continuous Diffusion Rivals Discrete in Language Modeling](langflow_continuous_diffusion_rivals_discrete_in_language_modeling.md)
- [\[NeurIPS 2026\] Token Time Continuous Diffusion for Language Modeling](https://en.papernotes.org/NeurIPS2026/llm_nlp/token_time_continuous_diffusion_for_language_modeling/)
- [\[NeurIPS 2026\] TUBE: Tangent Upper Bound on Evidence for Discrete Diffusion Language Models](https://en.papernotes.org/NeurIPS2026/llm_nlp/tube_tangent_upper_bound_on_evidence_for_discrete_diffu/)
- [\[NeurIPS 2026\] Continuous Latent Diffusion Language Model](continuous_latent_diffusion_language_model.md)
- [\[NeurIPS 2026\] Dependency-Guided Parallel Decoding in Discrete Diffusion Language Models](dependency_guided_parallel_decoding_in_discrete_diffusion_language_models.md)

</div>

<!-- RELATED:END -->

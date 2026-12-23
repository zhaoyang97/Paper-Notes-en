---
title: >-
  [Paper Note] LangFlow: Continuous Diffusion Rivals Discrete in Language Modeling
description: >-
  [NeurIPS 2026][LLM (Other)][Continuous Diffusion] Bridges continuous embedding-space diffusion with Flow Matching via Bregman divergence, introducing an information-uniform Gumbel noise schedule and ODE-based NLL bound to rival top discrete DLMs.
tags:
  - NeurIPS 2026
  - LLM (Other)
  - Continuous Diffusion
  - Flow Matching
  - Language Modeling
date: 2026-10-30
content_hash: 0ed06be4c8c375eb
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/langflow_continuous_diffusion_rivals_discrete_in_language_modeling/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/langflow_continuous_diffusion_rivals_discrete_in_language_modeling/) for clean math rendering, diagrams, and cross-venue search.

# LangFlow: Continuous Diffusion Rivals Discrete in Language Modeling

**Conference**: NeurIPS 2026  
**arXiv**: [2604.11748](https://arxiv.org/abs/2604.11748)  
**OpenReview**: [https://openreview.net/forum?id=fUzRdnKBK4](https://openreview.net/forum?id=fUzRdnKBK4)  
**Code**: [https://github.com/nealchen2003/LangFlow](https://github.com/nealchen2003/LangFlow)  
**Area**: LLM (Other)  
**Keywords**: Continuous Diffusion, Flow Matching, Language Modeling, Noise Scheduling, Self-Conditioning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/langflow_continuous_diffusion_rivals_discrete_in_language_modeling/](https://en.papernotes.org/NeurIPS2026/llm_nlp/langflow_continuous_diffusion_rivals_discrete_in_language_modeling/)  

## TL;DR
LangFlow bridges embedding-space continuous diffusion with Flow Matching via Bregman divergence, deriving a rigorous ODE-based perplexity bound and introducing an information-uniform Gumbel noise schedule alongside self-conditioning to rival and surpass state-of-the-art discrete diffusion language models.

## Background & Motivation
Continuous diffusion models have established themselves as the foundation for high-fidelity, controllable, and few-step generation in continuous domains like image, video, and robotic manipulation. These frameworks benefit from expressive latent trajectories, deterministic probability flow ODE sampling, and distillation tools such as consistency models. However, when extended to categorical language data, continuous diffusion language models (DLMs) have consistently trailed behind discrete counterparts. Discrete diffusion operates directly via continuous-time Markov chains to achieve competitive likelihoods, but it forfeits a continuous, editable latent space, inherently constraining controllable synthesis and few-step acceleration. Meanwhile, continuous diffusion on the probability simplex suffers severely from extreme sparsity in high-dimensional token simplexes.

These shortcomings revitalize interest in embedding-space diffusion, which embeds discrete tokens into continuous vector spaces to naturally circumvent simplex sparsity while preserving trajectory editability. Yet, embedding-space DLMs have remained fundamentally constrained by three unresolved challenges. First, their training objectives have often been heuristic; optimizing embedding regression via Mean Squared Error (MSE) causes severe geometric mode collapse where token embeddings clump together into indistinguishable clusters. Second, the literature has lacked an exact, tractable ODE-based negative log-likelihood (NLL) upper bound for evaluating perplexity (PPL), forcing practitioners to rely solely on stochastic SDE bounds that obstruct deterministic sampling analysis. Third, the lack of principled evaluation has obscured the design space, leading practitioners to blindly transplant image-based noise schedules that fail dramatically on discrete language geometry.

To dismantle these barriers, this work anchors embedding-space diffusion to the Flow Matching paradigm, demonstrating that standard cross-entropy training over predicted token distributions mathematically realizes Bregman divergence minimization with the true posterior. **Core idea: formulate continuous embedding diffusion through Bregman divergence Flow Matching, establish a principled ODE-based NLL bound for likelihood evaluation, and deploy an information-uniform Gumbel noise schedule alongside self-conditioning to match both the perplexity and sample quality of discrete diffusion.**

## Method

### Overall Architecture
LangFlow is formulated over a probability flow ordinary differential equation (PF-ODE) in the continuous token embedding space. In the training phase, clean token sequences are mapped to continuous embeddings via a learnable matrix and perturbed by Gaussian noise parameterized by the log noise-to-signal ratio $\gamma$. A Transformer predicts the categorical token posterior distribution supervised by cross-entropy loss, with self-conditioning intermittently injected. In the sampling phase, the model initializes from Gaussian prior noise, integrates deterministically backward along the PF-ODE trajectory using predicted expected embeddings to guide the velocity field, and decodes final tokens via an argmax projection.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Discrete Token Sequence x<br/>Length L, Vocab V"] --> B["Bregman Divergence Flow Matching<br/>Continuous embedding z & gamma-path perturbation"]
    B --> C["Information-Uniform Gumbel Scheduler<br/>Adaptive noise density aligned with entropy decay rate"]
    C --> D["Asymmetric Self-Conditioning<br/>Feeding prior step prediction z_SC"]
    D --> E["Probability Flow ODE Solver<br/>Deterministic numerical integration & argmax decoding"]
    E --> F["Generated Output Text Sequence"]
```

### Key Designs

**1. Bregman Divergence Flow Matching: Resolving Embedding Collapse via Cross-Entropy**

Prior continuous diffusion models commonly used Mean Squared Error (MSE) to regress continuous denoised embeddings $\hat{\bm{z}}$. However, the gradient of the MSE objective pushes all other token vectors toward the ground-truth token while pulling the ground truth toward the predicted weighted centroid, compressing nearest-neighbor distances close to zero and destroying vocabulary geometry. LangFlow addresses this by adopting Bregman divergence associated with a convex function $f$:
$$\mathcal{D}_{f}(\bm{p}, \bm{q}) = f(\bm{p}) - f(\bm{q}) - \nabla f(\bm{q}) \cdot (\bm{p} - \bm{q})$$
Selecting the negative entropy generating function $f(\bm{p}) = \bm{p} \cdot \log \bm{p}$ with one-hot target distributions $\bm{p} = \bm{1}_{x}$ reduces the Bregman divergence directly to the cross-entropy loss over token classifications. Thus, optimizing categorical cross-entropy $\ell_{\text{CE}}(\gamma)$ over model predictions $\hat{\bm{x}}_{\bm{\theta}}(\bm{z}_{\gamma}, \gamma)$ strictly matches the true categorical posterior without distorting the underlying embedding geometry. The continuous velocity field is then recovered deterministically by taking the embedding expectation:
$$\hat{\bm{z}}_{\bm{\theta}}^{(i)}(\bm{z}_{\gamma}, \gamma) = \sum_{k=1}^{V} \hat{x}_{\bm{\theta}}^{(i, k)}(\bm{z}_{\gamma}, \gamma) \bm{e}_{k} = \mathbf{E}^{\top} \hat{\bm{x}}_{\bm{\theta}}^{(i)}(\bm{z}_{\gamma}, \gamma)$$

**2. Principled ODE-Based Negative Log-Likelihood Bound: Rigorous Likelihood Benchmark**

Continuous DLMs previously relied on stochastic SDE formulations (such as NELBO in Plaid) whose inherent noise injection destroys deterministic bijectivity between prior and data spaces, hindering flow-based distillation. Utilizing the variance-preserving PF-ODE, LangFlow applies the Instantaneous Change of Variables theorem to trace continuous probability densities along the reverse ODE, establishing a rigorous variational upper bound on sequence negative log-likelihood:
$$\log p(\bm{x}) \geq \mathbb{E}\left[ \frac{LD}{2} - \frac{\|\bm{z}_{b}\|^{2}}{2\sigma_{b}^{2}} + \sum_{i=1}^{L} \log \hat{\bm{x}}_{\bm{\theta}}^{(i, x^{(i)})}(\bm{z}_{a}, a) - \int_{a}^{b} \frac{\alpha_{\gamma}}{2} \nabla \cdot \hat{\bm{z}}_{\bm{\theta}}(\bm{z}_{\gamma}, \gamma) \mathrm{d}\gamma \right]$$
Here, $\bm{z}_{b}$ represents the noisy prior state, the summation term provides the terminal discrete reconstruction likelihood, and the integral accounts for trajectory contraction via the divergence of the velocity field, tractable via Hutchinson's trace estimator. This bound provides continuous language models with a principled perplexity evaluation on equal theoretical footing with discrete diffusion and autoregressive baselines.

**3. Information-Uniform Principle and Learnable Gumbel Noise Scheduling: Overcoming Image Paradigm Waste**

Standard diffusion in vision employs uniform noise schedules in time $t \in [0, 1]$. In language modeling, however, token embeddings are isolated discrete clusters. Empirical analysis shows that cross-entropy loss drops to near-zero for $t > 0.2$, meaning over 80% of standard uniform sampling steps traverse an uninformative regime. LangFlow reparameterizes time via the logarithmic noise-to-signal ratio $\gamma = \log(\sigma_{t}^{2}/\alpha_{t}^{2})$ to expand resolution in high-noise zones. It introduces the *information-uniform principle*: each sampling step should achieve an equal reduction in posterior entropy $H_{\gamma}$. Profiling the empirical derivative $H_{\gamma}' = \mathrm{d}H_{\gamma}/\mathrm{d}\gamma$ reveals a pronounced right-skewed profile that matches a Gumbel distribution:
$$H_{\gamma} = H_{+\infty} \cdot \exp\left( -\exp\left( -\frac{\gamma - P_{\mu}}{P_{\beta}} \right) \right)$$
By parameterizing location $P_{\mu}$ and scale $P_{\beta}$ as learnable variables optimized via $\mathcal{L}_{\text{Scheduler}} = (\mathrm{stopgrad}(\ell_{\text{CE}}) - H_{\gamma})^{2}$, LangFlow dynamically matches the empirical information gain, reducing generative perplexity (Gen. PPL) from ~1000 to 154.2.

**4. Asymmetric Self-Conditioning: Concurrently Enhancing Likelihood and Generation Quality**

Self-conditioning feeds the model's unconditioned estimate from the prior step back into the network as an auxiliary input $\bm{z}_{\text{SC}}$. In discrete masked diffusion (e.g., MDLM), self-conditioning slightly aids generation quality but degrades validation perplexity (PPL worsens by +1.7), leading discrete DLM benchmarks to disable it. In continuous diffusion, however, self-conditioning serves as a crucial error-correcting anchor across continuous trajectories. As noise increases, posterior predictions tend to drift from specific semantic concepts toward high-frequency generic function words; self-conditioning preserves semantic orientation. Training with self-conditioning (activated at $p = 0.25$) drives LM1B validation PPL from 49.0 down to 30.0 while halving Gen. PPL from 154.2 to 81.5, demonstrating a unique synergistic benefit exclusive to continuous representations.

### Loss & Training
The overall training objective joint optimizes categorical cross-entropy and scheduler fitting:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}}(\bm{\theta}) + \mathcal{L}_{\text{Scheduler}}(P_{\mu}, P_{\beta}, H_{+\infty})$$
The backbone adopts a 130M-parameter DiT architecture identical to discrete diffusion baselines (12 layers, 12 attention heads, hidden dimension 768) with Rotary Position Embeddings (RoPE) and AdaLN time conditioning. Models are trained on LM1B (sequence length 128) and OpenWebText (sequence length 1024) with batch size 512 for 1M steps using AdamW (learning rate $3\times 10^{-4}$ with a 2,500-step linear warmup). Embeddings are sphere-normalized to $\sqrt{D} = \sqrt{768}$, and a tokenwise reconstruction bias $r$ is ramped up over the initial 5,000 steps.

## Key Experimental Results

### Main Results
LangFlow is evaluated against autoregressive Transformers, discrete absorbing diffusion (D3PM, SEDD, MDLM), discrete uniform/hybrid diffusion (UDLM, Duo), and prior continuous diffusion models (Diffusion-LM, Plaid, FLM) on LM1B and OpenWebText (OWT).

| Category | Model | LM1B Gen. PPL ↓ | LM1B PPL ↓ | OWT Gen. PPL ↓ | OWT PPL ↓ |
|---|---|---|---|---|---|
| Autoregressive Baseline | AR Transformer | 66.7 | 22.8 | 35.9 | 17.5 |
| Discrete Absorbing DLM | D3PM Absorb | – | 76.9 | – | – |
| Discrete Absorbing DLM | SEDD Absorb | 115.9 | 32.0 | – | 24.1 |
| Discrete Absorbing DLM | MDLM | 103.9 | 31.0 | 104.9 | 23.2 |
| Discrete Uniform DLM | SEDD Uniform | – | 40.3 | 103.6 | 29.7 |
| Discrete Uniform DLM | UDLM | 99.8 | 33.8 | – | 27.4 |
| Discrete Hybrid DLM | Duo | 97.6 | 33.6 | 77.6 | 25.2 |
| Continuous DLM | Diffusion-LM | – | 118.6 | – | – |
| Continuous DLM | Plaid | 77.3 | 32.4 | – | – |
| Continuous DLM | FLM (1024 steps) | 96.9 | – | 62.2 | – |
| **Continuous DLM (Ours)** | **LangFlow** | **92.2** | **30.0** | **36.5** | **24.6** |

Zero-shot transfer evaluation on 7 out-of-domain benchmarks for models trained on OpenWebText:

| Category | Model | PTB ↓ | Wikitext ↓ | LM1B ↓ | Lambada ↓ | AG News ↓ | Pubmed ↓ | Arxiv ↓ |
|---|---|---|---|---|---|---|---|---|
| Autoregressive | Transformer | 82.05 | 25.75 | 51.25 | 51.28 | 52.09 | 49.01 | 41.73 |
| Discrete DLM | SEDD Absorb | 100.09 | 34.28 | 68.20 | 49.86 | 62.09 | 44.53 | 38.48 |
| Discrete DLM | MDLM | 95.26 | 32.83 | 67.01 | 47.52 | 61.15 | 41.89 | 37.37 |
| Discrete DLM | Duo | 89.35 | 33.57 | 73.86 | 49.78 | 67.81 | 44.48 | 40.39 |
| **Continuous DLM (Ours)** | **LangFlow** | **81.20** | **32.28** | **68.21** | **46.93** | **69.41** | **46.74** | **38.47** |

### Ablation Study
Effect of Self-Conditioning (SC) on discrete MDLM versus continuous LangFlow on LM1B:

| Model Config | Gen. PPL ↓ | Δ (Gen. PPL) | PPL ↓ | Δ (PPL) | Note |
|---|---|---|---|---|---|
| MDLM (w/o SC) | 103.9 | – | 31.0 | – | Default discrete setting |
| MDLM (+ SC) | 94.9 | -9.0 | 32.7 | +1.7 | Generation improves but likelihood degrades |
| LangFlow (w/o SC) | 154.2 | – | 49.0 | – | Baseline continuous flow |
| LangFlow (+ SC) | 81.5 | -72.7 | 30.0 | -19.0 | Simultaneous dramatic gain in PPL and Gen. PPL |

### Key Findings
- **Asymmetric Paradigm Shift**: Self-conditioning induces contrary behaviors across modalities: it harms discrete diffusion likelihood but produces a massive 19.0-point PPL reduction and 72.7-point Gen. PPL drop in LangFlow, closing the longstanding performance gap between continuous and discrete DLMs.
- **Superior Sample Coherence on OWT**: LangFlow achieves an unprecedented Gen. PPL of 36.5 on OpenWebText, outperforming all discrete models (Duo 77.6, MDLM 104.9) and nearing the autoregressive gold standard (35.9).
- **Strong Zero-Shot Generalization**: LangFlow achieves state-of-the-art zero-shot PPL among all DLMs on PTB (81.20), Wikitext (32.28), and Lambada (46.93), outperforming autoregressive Transformers on 4 of 7 downstream transfer benchmarks.

## Highlights & Insights
- **Theoretical Bridge**: Resolving continuous diffusion's notorious embedding collapse by rigorously establishing categorical cross-entropy as a special case of Bregman divergence Flow Matching.
- **Modality-Aware Scheduling**: Demonstrating that transferring uniform image noise schedules to language is fundamentally flawed due to discrete token isolation, and solving this via an adaptive information-uniform Gumbel scheduler.
- **Enabler for Few-Step Distillation**: Replacing stochastic SDE formulations with a deterministic PF-ODE and a closed-form likelihood bound, opening the path for flow distillation and Consistency Models in continuous language modeling.

## Limitations & Future Work
- **Reduced Sample Entropy**: Generated text displays lower unigram entropy than some discrete counterparts (5.25 vs. 5.44 on OWT). Detailed analysis shows this stems from higher global recurrence of topical keywords across distant sentences rather than degenerated local n-gram repetition.
- **Model Scale**: Experiments are capped at 130M parameters; scaling laws up to multi-billion parameter regimes (e.g., 7B/14B) and extended context lengths remain to be validated.
- **Unaccelerated Few-Step Sampling**: While preserving deterministic ODE properties, sampling still requires 128–1024 function evaluations for peak quality; explicit flow distillation (e.g., Consistency Distillation) is needed for sub-10-step generation.

## Related Work & Insights
- **vs. Plaid**: Plaid combines SDEs with MSE embedding regression, incurring embedding space collapse and requiring cumbersome dynamic batching; LangFlow employs a principled Bregman divergence cross-entropy loss and a deterministic ODE bound, unlocking superior stability and scalability.
- **vs. MDLM & Duo**: Discrete diffusion models rely on discrete state transitions that discard smooth trajectory geometry; LangFlow proves that continuous flow in embedding space matches discrete likelihood while maintaining an editable latent representation.
- **vs. FLM**: FLM explores concurrent continuous flows without an exact likelihood bound; LangFlow provides the first rigorous ODE-based NLL bound, establishing a standard benchmark for continuous language generation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates embedding diffusion as Bregman Flow Matching, conceives an information-uniform Gumbel scheduler, and proves a tractable ODE likelihood bound.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously compares against retrained discrete and continuous models across LM1B, OWT, and 7 zero-shot transfer benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Cohesive narrative with deep mathematical clarity that illuminates the geometric divergence between visual and linguistic diffusion.
- Value: ⭐⭐⭐⭐⭐ Re-establishes continuous diffusion as a viable, highly competitive competitor to discrete diffusion and autoregressive models in NLP.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Token Time Continuous Diffusion for Language Modeling](https://en.papernotes.org/NeurIPS2026/llm_nlp/token_time_continuous_diffusion_for_language_modeling/)
- [\[NeurIPS 2026\] Continuous Diffusion Scales Competitively with Discrete Diffusion for Language](continuous_diffusion_scales_competitively_with_discrete_diffusion_for_language.md)
- [\[NeurIPS 2026\] Continuous Latent Diffusion Language Model](continuous_latent_diffusion_language_model.md)
- [\[NeurIPS 2026\] TUBE: Tangent Upper Bound on Evidence for Discrete Diffusion Language Models](https://en.papernotes.org/NeurIPS2026/llm_nlp/tube_tangent_upper_bound_on_evidence_for_discrete_diffu/)
- [\[NeurIPS 2026\] Dependency-Guided Parallel Decoding in Discrete Diffusion Language Models](dependency_guided_parallel_decoding_in_discrete_diffusion_language_models.md)

</div>

<!-- RELATED:END -->

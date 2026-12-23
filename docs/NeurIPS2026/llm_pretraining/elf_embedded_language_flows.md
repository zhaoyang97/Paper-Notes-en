---
title: >-
  [Paper Note] ELF: Embedded Language Flows
description: >-
  [NeurIPS 2026][LLM Pretraining][continuous diffusion language model] ELF introduces a continuous diffusion language model based on continuous-time Flow Matching that operates entirely within a continuous bidirectional embedding space and repurposes the shared-weight backbone as a discrete decoder only at the final step, dramatically outperforming discrete and continuous DLM baselines with fewer sampling steps and 10× fewer training tokens.
tags:
  - "NeurIPS 2026"
  - "LLM Pretraining"
  - "continuous diffusion language model"
  - "flow matching"
  - "continuous embedding space"
  - "weight-sharing decoder"
  - "classifier-free guidance"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_pretraining/elf_embedded_language_flows/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_pretraining/elf_embedded_language_flows/) for clean math rendering, diagrams, and cross-venue search.

# ELF: Embedded Language Flows

**Conference**: NeurIPS 2026  
**arXiv**: [2605.10938](https://arxiv.org/abs/2605.10938)  
**Code**: [https://github.com/lillian039/ELF](https://github.com/lillian039/ELF)  
**Area**: LLM Pretraining  
**Keywords**: continuous diffusion language model, flow matching, continuous embedding space, weight-sharing decoder, classifier-free guidance  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_pretraining/elf_embedded_language_flows/](https://en.papernotes.org/NeurIPS2026/llm_pretraining/elf_embedded_language_flows/)  

## TL;DR
ELF introduces a continuous diffusion language model based on continuous-time Flow Matching that operates entirely within a continuous bidirectional embedding space and repurposes the shared-weight backbone as a discrete decoder only at the final step, dramatically outperforming discrete and continuous DLM baselines with fewer sampling steps and 10× fewer training tokens.

## Background & Motivation
Diffusion and flow-based models have become the dominant foundation for continuous generative modeling in images and videos, yet their application to language modeling has seen mixed success. Instead, the leading diffusion language models (DLMs) predominantly operate directly over discrete tokens—either via masked absorbing states (e.g., MDLM) or uniform transition distributions (e.g., Duo). This divergence leaves an open question: does the historical performance gap of continuous DLMs stem from an inherent mismatch between diffusion and discrete language, or does it reflect underexplored architectural and algorithmic choices at the continuous-discrete interface?

A closer inspection of existing continuous DLMs reveals that their core bottleneck lies in the **rigid coupling between continuous latent flows and intermediate discrete token supervision**. Pioneering embedding-space models (such as Diffusion-LM, CDCD, DiffuSeq) and recent flow-based variants (e.g., FLM, LangFlow) enforce token-level cross-entropy losses or hard projections (such as simplex constraints or nearest-neighbor rounding) at every intermediate denoising step. This tightly binds intermediate flow states to vocabulary-level classifications, heavily penalizing the natural dynamics of continuous paths. Conversely, latent diffusion approaches (such as LD4LG) avoid per-step vocabulary supervision but rely on separate, complex decoders trained in disjoint stages, incurring substantial parameter overhead, sampling latency, and latent-distribution mismatch.

The angle of attack in this paper is to eliminate all intermediate discrete interventions, allowing the continuous flow process to evolve freely along high-dimensional continuous manifolds until the very end. **Core idea: formulate language generation as continuous-time Flow Matching within a continuous contextual embedding space using $x$-prediction, while repurposing the single denoiser network as the discrete token decoder at the final time step via weight sharing, natively unlocking the power of classifier-free guidance and stochastic sampling.**

## Method

### Overall Architecture
ELF frames language generation as continuous-time Rectified Flow within the continuous embedding space of a bidirectional contextual encoder. During training, input token sequences are first mapped to continuous contextual embeddings via a frozen pretrained T5-small encoder. The model is trained within a unified batch under two interleaved branches: a continuous denoising branch (sampling time steps $t \in [0, 1)$ supervised by velocity-field MSE loss) and a final-step decoding branch ($t = 1$ supervised by token-level cross-entropy loss). During inference, generation begins from pure Gaussian noise $\bm{z}_0 \sim \mathcal{N}(\bm{0}, \mathbf{I})$ and integrates forward along the predicted velocity field using a numerical ODE or SDE solver in continuous space. Only at the final step ($t = 1$) does the model switch to decoding mode, projecting the denoised embedding through an unembedding matrix to produce discrete tokens.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Discrete Tokens / Gaussian Prior Noise"] --> B["Bidirectional Contextual Embedding & Bottleneck"]
    B --> C["Continuous-Time Flow Matching Denoising"]
    C --> D["Single-Network Shared-Weight Discretization"]
    D --> E["Self-Conditioned CFG & Stochastic SDE Sampling"]
    E --> F["Generated Target Token Sequence"]
```

### Key Designs

**1. Bidirectional Contextual Embedding & Bottleneck: establishing a smooth continuous manifold**

Rather than perturbing lookup table embeddings or attempting unstable joint optimization of token embeddings, ELF constructs its continuous state space using representations from a frozen pretrained T5-small encoder. Contextual embeddings capture rich bidirectional dependencies, yielding a continuous space far superior to independent token embeddings or Gaussian codes. To prevent the curse of dimensionality and enforce natural low-dimensional manifold constraints, ELF incorporates a linear bottleneck: the 512-dimensional encoder output is first projected down to a 128-dimensional bottleneck before expanding to the 768-dimensional DiT hidden size. This compression filters extraneous high-frequency representation noise and stabilizes subsequent flow matching.

**2. Continuous-Time Flow Matching & $x$-Prediction: stabilizing high-dimensional trajectory dynamics**

ELF defines the continuous flow path between data $\bm{x}$ and Gaussian noise $\bm{\epsilon} \sim \mathcal{N}(\bm{0}, \mathbf{I})$ via linear interpolation (rectified flows):

$$\bm{z}_t = t \bm{x} + (1 - t) \bm{\epsilon}, \quad t \in [0, 1]$$

where the theoretical flow velocity is $\bm{v} = \frac{d\bm{z}}{dt} = \bm{x} - \bm{\epsilon}$. Standard Flow Matching parameterizes the velocity field directly ($\bm{v}$-prediction) or estimates noise ($\bm{\epsilon}$-prediction). However, in high-dimensional language embeddings, $\bm{\epsilon}$-prediction collapses completely, and $\bm{v}$-prediction degrades severely as embedding dimensions scale to 768 and 1024. ELF adopts clean data prediction ($\bm{x}$-prediction), directly modeling $\hat{\bm{x}} = \text{net}_\theta(\bm{z}_t, t)$ and computing the induced velocity via $\bm{v}_\theta(\bm{z}_t, t) = \frac{\hat{\bm{x}} - \bm{z}_t}{1 - t}$. The training loss minimizes velocity-field MSE:

$$\mathcal{L}_{\text{MSE}} = \mathbb{E}_{t, \bm{x}, \bm{\epsilon}} \left[ \frac{1}{(1 - t)^2} \|\bm{x}_\theta(\bm{z}_t, t) - \bm{x}\|^2 \right]$$

Predicting $\bm{x}$ natively conforms to the manifold hypothesis of natural language and directly harmonizes the denoising target with the final token-prediction objective.

**3. Single-Network Shared-Weight Discretization: eliminating separate decoder overhead**

In conventional Latent Diffusion Models (LDMs), bridging continuous representations back to discrete text requires training a separate autoregressive or non-autoregressive decoder. ELF recognizes that the boundary condition $t = 1$ in Flow Matching inherently corresponds to the clean data limit ($\bm{z}_t \to \bm{x}$). Instead of introducing a distinct decoder module, ELF trains the exact same denoiser network to act as a decoder at $t = 1$. The network is conditioned on 4 in-context mode tokens (`denoise` vs. `decode`). At $t = 1$, the network processes lightly corrupted embeddings $\tilde{\bm{z}}$, outputs clean embeddings, and projects them through a linear unembedding matrix $W$ to compute cross-entropy loss against ground-truth tokens $\bm{s}$:

$$\mathcal{L}_{\text{CE}} = \mathbb{E}_{\tilde{\bm{z}}} \left[ \text{CrossEnt}(W \bm{x}_\theta(\tilde{\bm{z}}), \bm{s}) \right]$$

This weight-sharing strategy removes all inference-time decoder parameter overhead and eliminates representation mismatch between two independent models.

**4. Self-Conditioned CFG & Stochastic SDE Sampling: high-fidelity few-step generation**

Classifier-free guidance (CFG) is central to controlling the quality-diversity trade-off in continuous diffusion models, yet it has proven largely intractable or ineffective in discrete token spaces. Operating in continuous vector space allows ELF to seamlessly inherit continuous guidance techniques. ELF adopts self-conditioning: during training, with 50% probability the network receives the intermediate clean prediction $\hat{\bm{x}}'$ concatenated along the channel dimension. At inference, the prediction from the previous step serves as the condition $\bm{c}$, enabling training-time CFG extrapolation without extra forward passes:

$$\bm{v}_{\text{cfg}}(\bm{z}_t \mid \bm{c}) = \omega \bm{v}(\bm{z}_t \mid \bm{c}) + (1 - \omega) \bm{v}(\bm{z}_t \mid \varnothing)$$

To further mitigate discretization error accumulation under small step budgets, ELF introduces an SDE-inspired sampler that injects a small amount of Gaussian perturbation at each step while adjusting time backward before taking the next step:

$$\tilde{\alpha} = 1 - \gamma \cdot dt, \quad \bm{z}_{\text{back}} = \tilde{\alpha} \bm{z} + (1 - \tilde{\alpha}) \bm{\epsilon}$$

This stochastic re-injection corrects early trajectory drift, enabling ELF to achieve state-of-the-art generation quality with as few as 16–32 steps.

### Loss & Training
ELF trains using a single unified batch where 80% of samples are assigned to the continuous denoising branch ($t \sim \text{LogitNormal}(-1.5, 0.8)$ with $\mathcal{L}_{\text{MSE}}$) and 20% to the discrete decoding branch ($t = 1$ with $\mathcal{L}_{\text{CE}}$). The backbone is a Diffusion Transformer (DiT) enhanced with SwiGLU activations, RMSNorm, RoPE rotary position embeddings, and QK-Norm. In-context conditioning tokens (time, mode, and CFG scale) replace parameter-heavy adaLN-Zero layers, reducing ELF-B parameters from 148M to 105M. Training uses the Muon optimizer (learning rate 0.002, batch size 512) for 5 epochs on OpenWebText, totaling only 45.2B effective training tokens.

## Key Experimental Results

### Main Results

On unconditional generation using OpenWebText (sequence length 1024), ELF-B (105M parameters) is compared against leading discrete diffusion language models (MDLM, Duo) and continuous flow models (FLM, LangFlow). ELF-B uses only ~45B training tokens—an order of magnitude less than the ~524B tokens required by baselines:

| Model | Parameters | Training Tokens | Sampling Steps | Gen. PPL (↓) | Unigram Entropy (↑) |
|---|---|---|---|---|---|
| MDLM | 170M | 524.3B | 1024 | 28.5 | 5.25 |
| Duo | 170M | 524.3B | 1024 | 24.5 | 5.24 |
| FLM | 170M | 524.3B | 1024 | 42.1 | 5.27 |
| LangFlow | 170M | 524.3B | 1024 | 38.6 | 5.23 |
| **ELF-B (Ours)** | **105M** | **45.2B (1/11.6)** | **32** | **24.08 ± 0.16** | **5.15 ± 0.002** |
| **ELF-B (Ours)** | **105M** | **45.2B** | **16** | **33.66 ± 1.09** | **5.16 ± 0.026** |
| **ELF-B (Ours)** | **105M** | **45.2B** | **8** | **67.32 ± 2.25** | **5.14 ± 0.085** |

On conditional sequence-to-sequence benchmarks (WMT14 German-to-English translation and XSum summarization), ELF-B also outperforms autoregressive and diffusion-based baselines:

| Model | Parameters | WMT14 De-En (BLEU ↑) | XSum (ROUGE-1 ↑) | XSum (ROUGE-2 ↑) | XSum (ROUGE-L ↑) |
|---|---|---|---|---|---|
| AR Baseline | 99M | 25.2 | 30.5 ± 0.13 | 10.2 ± 0.11 | 24.4 ± 0.12 |
| MDLM | 99M | 18.4 | 33.4 ± 0.11 | 11.6 ± 0.10 | 25.8 ± 0.10 |
| Duo | 170M (+35M) | 21.3 | 31.4 ± 0.12 | 10.1 ± 0.10 | 25.0 ± 0.12 |
| E2D2 | 99M | 24.8 | 28.4 ± 0.11 | 8.3 ± 0.09 | 22.0 ± 0.10 |
| CDCD | - | 24.9 | - | - | - |
| SeqDiffuSeq | - | 21.3 | 19.3 | 1.7 | 14.1 |
| **ELF-B (Ours)** | **105M (+35M)** | **26.4** | **36.0 ± 0.13** | **12.2 ± 0.11** | **27.8 ± 0.12** |

### Ablation Study

Comprehensive ablations evaluate prediction targets, bottleneck dimensions, denoising allocation ratios, and sampler designs:

| Configuration / Variant | Performance (Gen. PPL / Behavior) | Key Findings & Analysis |
|---|---|---|
| $\bm{x}$-prediction (Default) | Robust across all dimensions (512–1024) | Clean data prediction aligns with natural language manifolds |
| $\bm{v}$-prediction | Competitive at 512-d, degrades at 768/1024-d | Velocity prediction conflicts with shared-weight discrete decoding |
| $\bm{\epsilon}$-prediction | Complete collapse (PPL > 300 or Entropy < 5.0) | Standard noise prediction fails in high-dimensional text embeddings |
| Bottleneck dimension 128 (Default) | Best trade-off (optimal PPL with Entropy > 5.15) | Balances low-dimensional manifold projection and expressive capacity |
| Bottleneck dimension 32 | Lower PPL but collapsed diversity (Entropy < 5.0) | Over-compression forces repetitive generations |
| Bottleneck dimension 512 | Higher PPL | Insufficient regularization over high-dimensional noise |
| Denoising probability 0.8 (Default) | Gen. PPL = 24.08, optimal Pareto frontier | 80% continuous flow learning provides sufficient velocity modeling |
| Denoising probability 0.2 | Substantially worse Gen. PPL | Over-emphasizing discrete mapping compromises trajectory flow |
| Separate 2-Stage Decoder | Comparable frontier, worse in low-PPL regime | Shared-weight design removes pipeline complexity and redundant weights |
| SDE Sampler ($\gamma = 1.5$) | 32 steps: PPL 24.08; 16 steps: PPL 33.66 | Stochastic noise re-injection repairs early drift better than ODE |

### Key Findings
- **Shared-weight denoiser-decoder is highly effective**: Flow Matching at $t = 1$ naturally aligns with clean data recovery. Merging the denoiser and decoder into a single architecture via in-context mode tokens eliminates external decoder networks without sacrificing generation quality.
- **Continuous CFG drives major efficiency gains**: Thanks to continuous velocity parameterization and self-conditioning, sweeping the guidance scale $\omega$ establishes an effective quality-diversity frontier, an advantage fundamentally unavailable to discrete token diffusions.
- **Data efficiency improved by 10×**: Operating along straight, rectified flow trajectories in continuous contextual space enables convergence within only 45.2B tokens, compared to >520B tokens for discrete counterparts.

## Highlights & Insights
- **Minimalist continuous-discrete interface**: By deferring all discretization to $t = 1$, ELF frees intermediate dynamics from discrete distortion while retaining direct token recovery at the terminal boundary.
- **The pivotal role of $x$-prediction**: Formulating the flow network to predict clean embeddings $\bm{x}$ simultaneously solves high-dimensional regression instability and establishes direct semantic compatibility with the linear unembedding matrix $W$.
- **Extensible to progressive distillation**: As demonstrated in Appendix B, ELF seamlessly supports progressive distillation (ELF+PD), compressing 64 teacher steps into 1–4 student steps and achieving 34.33 PPL in just 4 steps.

## Limitations & Future Work
- **Dependency on pretrained encoder quality**: While the bidirectional encoder is frozen and discarded at inference, the geometric regularity of the continuous space relies heavily on the representation capacity of the training encoder.
- **Absence of exact likelihood evaluation**: Because continuous Flow Matching models velocity fields rather than transition probabilities, exact test perplexity (Validation PPL) cannot be evaluated directly without auxiliary distillation.
- **Context length scalability**: Evaluations were conducted on sequences up to 1024 tokens; extending to extreme context lengths (e.g., 8k–32k tokens) warrants further exploration of long-range flow stability.

## Related Work & Insights
- **vs. MDLM / Duo (Discrete Diffusion Models)**: MDLM and Duo operate on discrete absorbing states or uniform transition matrices, requiring 512–1024 sampling steps and large training budgets; ELF leverages continuous flow integration and continuous CFG to reach superior quality within 32 steps and 10× fewer training tokens.
- **vs. Diffusion-LM / CDCD (Early Continuous DLMs)**: Early continuous models imposed vocabulary-level cross-entropy loss or nearest-neighbor rounding at every intermediate step; ELF eliminates all intermediate discrete interventions, preserving clean flow dynamics.
- **vs. LD4LG / LDLM (Latent Diffusion Models)**: Standard latent diffusion models require an independent, dedicated decoder network to map latent vectors back to text; ELF unifies denoising and decoding within a single shared-weight network.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant reconciliation of continuous flow matching and discrete language decoding through a minimalist shared-weight formulation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive coverage of unconditional generation, translation, summarization, architectural ablations, scaling laws, and progressive distillation.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, disciplined mathematical formulation, and rigorous experimental presentation.
- Value: ⭐⭐⭐⭐⭐ Provides compelling evidence that continuous diffusion language models can outperform discrete counterparts, setting a new benchmark for non-autoregressive text generation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] Alternating Gradient Flows: A Theory of Feature Learning in Two-layer Neural Networks](../../NeurIPS2025/llm_pretraining/alternating_gradient_flows_a_theory_of_feature_learning_in_two-layer_neural_netw.md)
- [\[NeurIPS 2026\] LoopRPT: Reinforcement Pre-Training for Looped Language Models](looprpt_reinforcement_pre-training_for_looped_language_models.md)
- [\[NeurIPS 2026\] Extracting Training Data from Diffusion Language Models via Infilling](https://en.papernotes.org/NeurIPS2026/llm_pretraining/extracting_training_data_from_diffusion_language_models_via_infilling/)
- [\[NeurIPS 2026\] Looped Diffusion Language Models](looped_diffusion_language_models.md)
- [\[NeurIPS 2026\] Scratchpad Patching: Decoupling Compute from Patch Size in Byte-Level Language Models](https://en.papernotes.org/NeurIPS2026/llm_pretraining/scratchpad_patching_decoupling_compute_from_patch_size_in_byte-level_language_mo/)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] Self-Rewarding Sequential Monte Carlo for Masked Diffusion Language Models
description: >-
  [NeurIPS 2026][LLM (Other)][Masked Diffusion Language Models] This paper introduces Self-Rewarding Sequential Monte Carlo (SR-SMC), an inference-time scaling algorithm that leverages trajectory-level cumulative confidence as particle importance weights to steer discrete masked diffusion decoding toward globally coherent, high-quality solutions without external rewards.
tags:
  - "NeurIPS 2026"
  - "LLM (Other)"
  - "Masked Diffusion Language Models"
  - "Sequential Monte Carlo"
  - "Inference-time Scaling"
  - "Self-Rewarding"
  - "Particle Resampling"
date: 2026-10-30
content_hash: 5db53040eeb2e361
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/self-rewarding_sequential_monte_carlo_for_masked_diffusion_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/self-rewarding_sequential_monte_carlo_for_masked_diffusion_language_models/) for clean math rendering, diagrams, and cross-venue search.

# Self-Rewarding Sequential Monte Carlo for Masked Diffusion Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2602.01849](https://arxiv.org/abs/2602.01849)  
**OpenReview**: [https://openreview.net/forum?id=gFBldFk335](https://openreview.net/forum?id=gFBldFk335)  
**Code**: [https://github.com/Algolzw/self-rewarding-smc](https://github.com/Algolzw/self-rewarding-smc)  
**Area**: LLM (Other)  
**Keywords**: Masked Diffusion Language Models, Sequential Monte Carlo, Self-Rewarding, Inference-time Scaling, Particle Resampling  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/self-rewarding_sequential_monte_carlo_for_masked_diffusion_language_models/](https://en.papernotes.org/NeurIPS2026/llm_nlp/self-rewarding_sequential_monte_carlo_for_masked_diffusion_language_models/)  

## TL;DR
Addressing the myopic path collapse of masked diffusion language models caused by greedy step-wise confidence remasking, this paper proposes Self-Rewarding Sequential Monte Carlo (SR-SMC), which rigorously derives trajectory-level cumulative confidence as particle importance weights to steer diffusion sampling toward globally high-confidence solutions without extra training or external reward verifiers.

## Background & Motivation
Discrete masked diffusion language models (MDLMs) have emerged as a promising non-autoregressive alternative to standard autoregressive generation, offering native bidirectional context modeling and parallelized iterative unmasking. However, contemporary MDLMs (e.g., MDLM, BD3-LMs, LLaDA, and Dream) almost universally rely on greedy, step-wise confidence-based remasking heuristics. Under this paradigm, only tokens with the highest prediction probabilities are retained at each reverse denoising step, while low-confidence tokens are remasked. This greedy decoding behavior is inherently myopic and fragile: early sub-optimal token commitments or local hallucinations cascade irreversibly through subsequent reverse steps, causing rapid collapse in trajectory diversity and trapping generation in poor local optima.

Existing inference-time scaling techniques for diffusion models frequently attempt to resolve trajectory collapse by steering generation toward high-reward regions via external reward models, such as classifiers enforcing fluency, toxicity constraints, or structural templates. Nonetheless, such approaches rely heavily on task-specific external verifiers that require manual tuning and fail to generalize across diverse open-ended discrete text generation tasks. Furthermore, naively increasing single-trajectory denoising steps yields diminishing returns due to the persistent short-sightedness of greedy remasking. A fundamental tension thus persists between the local step-wise confidence outputs of discrete diffusion models and the global coherence of generation trajectories.

This paper tackles this limitation by revisiting diffusion sampling through the foundational lens of probability path measures: since discrete diffusion models naturally provide exact posterior predictive likelihoods at each denoising step, the accumulated likelihood across newly unmasked tokens can serve as an intrinsic signal of trajectory quality. **Core idea: reformulate the reverse sampling of masked diffusion language models as a Feynman-Kac path measure model, deploying an interacting particle system to explore multiple unmasking trajectories in parallel and using trajectory-level cumulative confidence as intrinsic importance weights within a sequential Monte Carlo (SMC) framework for training-free, self-rewarding inference scaling.**

## Method

### Overall Architecture
Self-Rewarding Sequential Monte Carlo (SR-SMC) takes a fully masked token sequence and a pretrained discrete masked diffusion model as input, and outputs a completely unmasked, globally confident text sequence. The algorithm maintains an interacting system of $N$ parallel diffusion processes termed particles. As the reverse process iterates backward from $t = T$ to $t = 0$, the particle system executes three sequential phases at each step: adaptive resampling (Resample) to replicate high-potential trajectories, local diffusion propagation (Propagate) using model predictions and remasking heuristics, and trajectory-level self-rewarding weight accumulation (Re-weight) based on the joint confidence of accepted tokens. The end-to-end framework is depicted in the following flowchart:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Fully Masked Initialization<br/>N parallel [MASK] particles"] --> B["Adaptive Resampling & Degeneracy Check<br/>Triggered dynamically via ESS"]
    B --> C["Diffusion Kernel Local Propagation<br/>Gumbel-Max sampling & remasking"]
    C --> D["Trajectory Self-Reward Weight Update<br/>Accumulating joint token confidence"]
    D -->|Time step t > 1| B
    D -->|Terminal step t = 0| E["Global Optimal Particle Selection<br/>Output sequence with maximum weight"]
```

### Key Designs

**1. Feynman-Kac Path Formulation and Bootstrap Proposal: Grounding Self-Steering in Probability Theory**
To overcome the lack of trajectory-level evaluation in traditional diffusion decoding, the authors establish a formal Feynman-Kac path measure framework over discrete diffusion reverse trajectories. Let the unnormalized target path measure satisfy the recursion $\tilde{\pi}_{t-1}(\mathbf{x}_{t-1:T}) = \tilde{\pi}_{t}(\mathbf{x}_{t:T}) K_t(\mathbf{x}_t, \mathbf{x}_{t-1}) G_{t-1}(\mathbf{x}_t, \mathbf{x}_{t-1})$, where the transition kernel $K_t$ corresponds exactly to the discrete reverse transition of masked diffusion:
$$K_t(\mathbf{x}_t, \mathbf{x}_{t-1}) = \prod_{j=1}^L p_\theta(\mathbf{x}_{t-1}(j) \mid \mathbf{x}_t)$$
By setting the sequential Markov proposal distribution $q_{t-1}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ to be identical to the diffusion reverse transition kernel $K_t(\mathbf{x}_t, \mathbf{x}_{t-1})$ (the Bootstrap SMC design), the high-dimensional transition kernels in the numerator and denominator cancel out analytically. This mathematical cancellation guarantees that particle propagation remains naturally faithful to the pretrained reverse dynamics without requiring auxiliary proposals, formally demonstrating that using model confidence as a sequential self-reward is a mathematically consistent property rather than an ad-hoc heuristic.

**2. Trajectory-Level Self-Rewarding Weight Update: Eliminating Step-Wise Greedy Myopia**
To quantify particle trajectory plausibility, the potential function $G_{t-1}(\mathbf{x}_t, \mathbf{x}_{t-1})$ is defined as the joint probability of all newly accepted (unmasked) tokens in subset $\mathcal{S}_t$. Consequently, the incremental importance weight for particle $i$ at step $t-1$ simplifies to the product of token prediction confidences across the unmasked positions:
$$\tilde{w}_{t-1}(\mathbf{x}_{t-1:T}) = \prod_{j \in \mathcal{S}_t} \mathbf{c}_t(j) = \prod_{j \in \mathcal{S}_t} p_\theta(\hat{\mathbf{x}}_0(j) \mid \mathbf{x}_t)$$
Because importance weights accumulate multiplicatively along the reverse denoising path, the final particle weight represents the global joint likelihood of all tokens at the respective steps they were finalized. Unlike standard sampling that enforces hard token truncation at every individual step, SR-SMC tolerates temporarily lower-confidence tokens in early steps, allowing promising candidates to survive and accumulate global trajectory confidence to overcome early local missteps.

**3. Adaptive Resampling and Controlled Stochasticity: Balancing Diversity and Exploration Efficiency**
Unconditional resampling at every diffusion step risks premature path degeneracy and incurs excessive particle synchronization overhead. To prevent this, the algorithm tracks particle weight variance using the Effective Sample Size (ESS):
$$\mathrm{ESS} = \frac{1}{\sum_{i=1}^N (w_t^i)^2}$$
Resampling is triggered only when severe weight degeneracy occurs ($\mathrm{ESS} < N/2$), eliminating low-probability trajectories and replicating dominant candidates; for block-wise diffusion LLMs (dLLMs), resampling is naturally aligned with block boundaries. Additionally, token sampling during particle propagation incorporates the Gumbel-Max trick governed by temperature $\tau$, injecting calibrated stochasticity to encourage exploratory diversity while particle resampling steers trajectories away from degraded generation modes.

### Loss & Training
SR-SMC is an entirely **training-free inference-time scaling** algorithm that requires no parameter fine-tuning, loss modifications, or auxiliary reward models. It functions as a plug-and-play decoding wrapper for any pretrained discrete masked diffusion model. At inference time, compute allocation is dynamically adjusted through the particle count $N$ and denoising steps $T$. For diffusion large language models (such as LLaDA-1.5 and Dream-7B), SR-SMC seamlessly interfaces with KV caching and threshold-based parallel block decoding, turning parallel hardware capacity into substantial generation quality gains with minimal wall-clock overhead.

## Key Experimental Results

### Main Results
The authors evaluate SR-SMC on unconditional language modeling (OpenWebText pretraining, measured by GPT2-Large generative perplexity Gen. PPL and number of function evaluations NFEs) and diffusion LLM reasoning benchmarks (GSM8K, MATH, HumanEval, MBPP). The primary results demonstrate substantial gains across model architectures and sequence lengths:

| Model / Architecture | Benchmark / Length | Ours (SR-SMC) | Baseline | Gain / Improvement |
|---|---|---|---|---|
| MDLM (Diffusion) | OpenWebText (L=1024 Gen. PPL ↓) | **25.8** (4K NFEs) | 46.8 (1K NFEs) | **-21.0 PPL (44.9% relative reduction)** |
| BD3-LMs ($L'=4$) | OpenWebText (L=1024 Gen. PPL ↓) | **16.1** (4K NFEs) | 25.7 (1K NFEs) | **-9.6 PPL (approaching AR baseline 14.1)** |
| BD3-LMs ($L'=4$) | OpenWebText (L=2048 Gen. PPL ↓) | **15.1** (8K NFEs) | 23.6 (2K NFEs) | **-8.5 PPL** |
| LLaDA-1.5 (dLLM) | GSM8K 5-shot ($L=512$ Acc ↑) | **82.0%** | 80.4% | **+1.6%** |
| LLaDA-1.5 (dLLM) | MATH 4-shot ($L=512$ Acc ↑) | **45.4%** | 41.4% | **+4.0%** |
| LLaDA-1.5 (dLLM) | HumanEval 0-shot ($L=512$ Acc ↑) | **41.5%** | 35.4% | **+6.1%** |
| LLaDA-1.5 (dLLM) | Average 4-task ($L=512$ Acc ↑) | **53.0%** | 49.4% | **+3.6%** |
| Dream-7B (dLLM) | HumanEval 0-shot ($L=512$ Acc ↑) | **53.7%** | 45.1% | **+8.6%** |
| Dream-7B (dLLM) | MBPP 3-shot ($L=256$ Acc ↑) | **48.6%** | 42.0% | **+6.6%** |
| Dream-7B (dLLM) | Average 4-task ($L=512$ Acc ↑) | **56.4%** | 51.8% | **+4.6%** |

### Ablation Study
The particle count $N$ represents the primary compute-scaling knob during inference. The table below illustrates the impact of scaling particle count $N$ on LLaDA-1.5 and Dream-7B across four reasoning benchmarks ($L=256$, where $N=1$ represents standard parallel greedy decoding):

| Model | Particle Count ($N$) | GSM8K (5-shot) | MATH (4-shot) | HumanEval (0-shot) | MBPP (3-shot) | Average Accuracy (%) |
|---|---|---|---|---|---|---|
| LLaDA-1.5 | $N=1$ (Greedy baseline) | 79.8 | 38.2 | 38.7 | 40.4 | 49.3 |
| LLaDA-1.5 | $N=2$ | 81.7 | 41.8 | 39.0 | 44.2 | 51.7 |
| LLaDA-1.5 | $N=3$ | 80.7 | 41.8 | 39.0 | 44.2 | 51.4 |
| LLaDA-1.5 | $N=4$ (Default setting) | 80.7 | 41.8 | 41.5 | 44.2 | **52.1 (+2.8)** |
| Dream-7B | $N=1$ (Greedy baseline) | 76.2 | 41.6 | 47.9 | 42.0 | 51.9 |
| Dream-7B | $N=2$ | 76.3 | 43.2 | 52.4 | 43.6 | 53.9 |
| Dream-7B | $N=3$ | 77.9 | 45.6 | 54.6 | 44.2 | 55.6 |
| Dream-7B | $N=4$ (Default setting) | 78.0 | 45.2 | 53.7 | 48.6 | **56.4 (+4.5)** |

### Key Findings
- **Particle "Overtake" Validates Non-Trivial Global Exploration**: Tracking 640 generation blocks across benchmarks revealed that on average **27.6%** of blocks (30.8% on MATH and 30.6% on HumanEval) ended with a winning particle that was *not* the dominant particle at the block start. This confirms that SR-SMC does not simply perform minor jittering around a greedy path; instead, resampling successfully preserves initially non-dominant trajectories with superior long-term potential, overcoming irreversible greedy traps.
- **Robustness Across Gumbel Noise Temperatures**: Under standard decoding, baseline models collapse severely at low sampling temperatures due to deterministic token repetition (e.g., Dream-7B drops to 1.80% on MBPP at $\tau=0.1$). In contrast, SR-SMC maintains stable performance across the full spectrum $\tau \in [0.0, 1.0]$ (retaining 43.4% on MBPP at $\tau=0.1$), substantially widening the hyper-parameter operating window for discrete diffusion models.
- **Quality Enhancement Without Diversity Degradation**: Token entropy analysis confirmed that while generative perplexity dropped dramatically, output entropy ($5.41 \sim 5.49$ at $L=2048$) remained closely matched to original human text entropy (5.44), proving that SR-SMC avoids collapsing into low-entropy degenerate text.

## Highlights & Insights
- **Analytic Cancellation via Bootstrap SMC Formulation**: By adopting the diffusion reverse kernel directly as the SMC proposal distribution, the transition ratio cancels out exactly, providing an elegant statistical proof that the product of accepted token confidences is the rigorous incremental importance weight.
- **Inference-Time Compute Translation Without External Verifiers**: SR-SMC breaks the prevailing dependency on external reward models for diffusion test-time scaling, delivering a universal, reward-free mechanism that translates parallel inference compute directly into text quality improvements.
- **Cross-Domain Generality for Discrete Diffusion**: The particle competition and resampling mechanisms can readily transfer to other non-autoregressive discrete generation tasks (e.g., discrete code synthesis, molecular sequence generation, and discrete text infilling) to mitigate cascading error accumulation.

## Limitations & Future Work
- **Linear Compute and Memory Overhead with Particle Scaling**: Maintaining $N$ interacting particles increases function evaluations (NFEs) and activation memory by approximately $N \times$, which poses memory bandwidth bottlenecks when running large dLLMs on long-context generation.
- **Intrinsic Susceptibility to Overconfident Model Hallucinations**: Since the self-rewarding signal relies purely on internal model likelihood, the algorithm cannot correct errors when the base diffusion model is consistently overconfident in an incorrect fact.
- **Opportunity for Look-Ahead and Twisted Proposals**: The current framework uses the prior reverse kernel as the proposal distribution; incorporating lightweight look-ahead or twisted transition proposals could further guide particle exploration and prune unpromising branches earlier.

## Related Work & Insights
- **vs Particle Gibbs for DLMs (Dang et al., 2025)**: Relies on task-specific external reward models and complex particle Gibbs sweeps; SR-SMC is entirely reward-free and extracts steering signals intrinsically from diffusion likelihoods.
- **vs Standard Greedy Remasking (Sahoo et al., 2024 / MDLM)**: Standard remasking irrevocably discards low-confidence tokens at each individual step; SR-SMC maintains multiple candidates in parallel, preventing catastrophic path collapse.
- **vs Fast-dLLM (Wu et al., 2025b)**: Fast-dLLM targets inference acceleration via KV caching and single-path parallel decoding; SR-SMC builds on top of this efficient foundation to convert parallel hardware throughput into higher generation fidelity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant formulation linking Feynman-Kac path measures with discrete masked diffusion to derive reward-free importance weights.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thorough validation across 4 diffusion models (MDLM, BD3-LMs, LLaDA-1.5, Dream-7B) on perplexity, code generation, and mathematical reasoning with rich overtake and temperature ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, rigorous mathematical derivations, and informative experimental figures.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational framework for training-free, test-time scaling in masked diffusion language models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Ensembling Language Models with Sequential Monte Carlo](https://en.papernotes.org/NeurIPS2026/llm_nlp/ensembling_language_models_with_sequential_monte_carlo/)
- [\[NeurIPS 2026\] Re-evaluating Confidence Remasking in Masked Diffusion Language Models](https://en.papernotes.org/NeurIPS2026/llm_nlp/re-evaluating_confidence_remasking_in_masked_diffusion_language_models/)
- [\[NeurIPS 2026\] Diffusion-State Policy Optimization for Masked Diffusion Language Models](diffusion_state_policy_optimization_for_masked_diffusion_language_models.md)
- [\[NeurIPS 2026\] Reconsidering Positional Supervision in Masked Diffusion Language Model Training](https://en.papernotes.org/NeurIPS2026/llm_nlp/reconsidering_positional_supervision_in_masked_diffusion_language_model_training/)
- [\[NeurIPS 2026\] GDSD: Reinforcement Learning as Guided Denoiser Self-Distillation for Diffusion Language Models](gdsd_reinforcement_learning_as_guided_denoiser_self-distillation_for_diffusion_l.md)

</div>

<!-- RELATED:END -->

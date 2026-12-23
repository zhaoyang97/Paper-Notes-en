---
title: >-
  [Paper Note] LLM Priors and the Direction of Ignorance
description: >-
  [ICLR 2027][Interpretability][Unembedding Geometry] Discovers a single unembedding direction encoding the corpus unigram prior, inducing a tempered Bayesian loading factor that enables inference-time reasoning steering.
tags:
  - ICLR 2027
  - Interpretability
  - Unembedding Geometry
  - Tempered Bayes
  - Inference-Time Steering
date: 2026-12-19
content_hash: cd3faa29a4510553
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/llm_priors_and_the_direction_of_ignorance/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/llm_priors_and_the_direction_of_ignorance/) for clean math rendering, diagrams, and cross-venue search.

# LLM Priors and the Direction of Ignorance

**Conference**: ICLR 2027  
**arXiv**: [2609.02959](https://arxiv.org/abs/2609.02959)  
**OpenReview**: [https://openreview.net/forum?id=2wtiLzDgGs](https://openreview.net/forum?id=2wtiLzDgGs)  
**Code**: [https://github.com/AntonioLiu97/direction-of-ignorance](https://github.com/AntonioLiu97/direction-of-ignorance)  
**Area**: Interpretability  
**Keywords**: unembedding geometry, unigram prior, tempered Bayesian inference, mechanistic interpretability, inference-time steering  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/llm_priors_and_the_direction_of_ignorance/](https://en.papernotes.org/ICLR2027/interpretability/llm_priors_and_the_direction_of_ignorance/)  

## TL;DR
This paper reveals that decoder-only LLMs encode the training corpus unigram prior along a single direction in the unembedding matrix ("the direction of ignorance"), yielding a dimensionless tempered Bayesian prior exponent $\lambda$ whose inference-time attenuation reduces remaining GSM8K errors by 14.3% on Llama-3.2-3B-Instruct and 17.8% on Gemma-3-12B-Instruct.

## Background & Motivation
Autoregressive language models must emit a next-token distribution at every step, whether the preceding text offers sharp logical constraints or vague, uninformative clues. Falling back on a Bayesian prior—predicting tokens according to their raw corpus unigram frequency—is a principled statistical default under uncertainty. Prior behavioral studies have established that LLMs rely heavily on unigram statistics early in training and under weak context, while embedding-geometry studies have long observed that token frequencies align with the top principal components of output embeddings, typically treating this anisotropy as a representation degeneration defect to be removed.

Mechanistically, however, how LLMs store and dynamically modulate this unigram prior has remained unclear. Recent work identified "token frequency neurons" in MLP layers whose activations pull logits toward or away from unigram frequencies, yet hunting and ablating tens of thousands of individual units is expensive and architecture-specific. Moreover, modern untied transformers rarely rely on final-layer bias terms to store word frequencies, implying that the prior must reside in the weight geometry itself. Existing decoding-time prior suppression methods (such as contrastive decoding or anti-language models) also operate as external heuristics without a calibrated link to internal representations.

Rather than searching for isolated neurons, this paper examines the linear geometry of the unembedding matrix through which every residual-stream update must pass. **Core idea: recover a unique "direction of ignorance" $\bm{d}_{\mathrm{prior}}$ from the unembedding matrix via a single forward-pass-free least-squares fit, then orthogonally decompose any final prediction state along this axis into a tempered Bayesian unigram prior raised to exponent $\lambda$ and an orthogonal context-driven likelihood, enabling cross-model measurement and causal inference-time steering.**

## Method

### Overall Architecture
The framework operates on the final pre-unembedding prediction state $\bm{y} \in \mathbb{R}^{d_{\mathrm{model}}}$ (the last-layer residual stream after final LayerNorm/RMSNorm and before multiplying by the unembedding matrix $\bm{W} \in \mathbb{R}^{|\mathcal{V}| \times d_{\mathrm{model}}}$). It consists of three stages: an offline closed-form regression that extracts $\bm{d}_{\mathrm{prior}}$ from $\bm{W}$ and corpus token counts without running the model; an online orthogonal decomposition that reads out a calibrated, dimensionless prior loading factor $\lambda$ with an exact tempered Bayesian interpretation; and an inference-time intervention that multiplicatively rescales $\lambda$ to steer the trade-off between corpus prior and contextual evidence.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Unembedding Matrix W + Pile Unigram Counts"] --> B["Forward-Pass-Free OLS Recovery<br/>Centered least-squares fit for d_prior"]
    B --> C["Orthogonal Decomposition & Tempered Bayes<br/>y = λ d_prior + y_context"]
    X["Final Prediction State y"] --> C
    C -->|Diagnostic Readout| D["Track Prior Loading Factor λ<br/>Context dynamics / scaling / post-training"]
    C -->|Causal Intervention| E["Inference-Time Prior Recalibration<br/>y(α) = αλ d_prior + y_context"]
    E --> F["Recalibrated Next-Token Distribution"]
```

### Key Designs

**1. Forward-Pass-Free OLS Recovery: Extracting the Unigram Prior Directly from Unembedding Weights**

To avoid costly corpus-scale forward passes or neuron-by-neuron ablations, the authors recover the unigram prior direction directly from the unembedding matrix $\bm{W}$ and empirical token frequencies. Text is streamed from `monology/pile-uncopyrighted` and tokenized with each model's tokenizer. Because BPE vocabularies contain long tails of poorly estimated or under-trained tokens, the support is restricted to $\mathcal{V}_c$, the top $c=0.7$ fraction of most frequent tokens, where $\bm{p}_{\mathrm{unigram}}$ is renormalized. Since softmax is invariant to adding a constant across logits, both the restricted unembedding rows and the log-frequency vector are mean-centered over $\mathcal{V}_c$ (denoted $\widetilde{\bm{W}}$ and $\widetilde{\bm{\ell}}$), absorbing the intercept before solving an unconstrained ordinary least-squares problem:

$$\bm{d}_{\mathrm{prior}} := \arg\min_{\bm{d}'} \left\|\widetilde{\bm{\ell}} - \widetilde{\bm{W}}\bm{d}'\right\|_2^2$$

Factoring the solution as $\bm{d}_{\mathrm{prior}} = \beta \hat{\bm{d}}_{\mathrm{prior}}$ with $\beta = \|\bm{d}_{\mathrm{prior}}\|_2$ yields a unique unit direction and scale whenever $\widetilde{\bm{W}}$ has full column rank (which holds numerically for every model tested). By the normal equations, the fit residual is strictly orthogonal to the column space of $\widetilde{\bm{W}}$, meaning no other direction can linearly capture additional unigram information through the unembedding. Fit quality in probability space is measured via normalized KL divergence, $\mathrm{nKL} := D_{\mathrm{KL}}(\bm{p}_{\mathrm{unigram}} \| \bm{p}_{\mathrm{prior}}) / D_{\mathrm{KL}}(\bm{p}_{\mathrm{unigram}} \| \bm{p}_{\mathrm{uniform}})$, where $\bm{p}_{\mathrm{prior}} := \operatorname{softmax}(\bm{W}\bm{d}_{\mathrm{prior}})$ so that $0$ indicates exact recovery and $1$ matches the uniform baseline.

**2. Orthogonal Decomposition & Tempered Bayes: Calibrating $\lambda$ Across Model Sizes and Families**

Raw dot products in residual streams cannot be compared across architectures with different hidden norms or weight scales. The authors decompose any final prediction state orthogonally as $\bm{y} = \lambda \bm{d}_{\mathrm{prior}} + \bm{y}_{\mathrm{context}}$ with $\bm{y}_{\mathrm{context}} \perp \bm{d}_{\mathrm{prior}}$, defining the prior loading factor as $\lambda := \hat{\bm{d}}_{\mathrm{prior}}^{\top}\bm{y} / \beta$. Dividing by the fitted norm $\beta$ cancels the scale of the residual stream and unembedding, rendering $\lambda$ dimensionless and directly comparable across models.

Multiplying this decomposition by $\bm{W}$ and applying softmax cancels the partition function of $\bm{p}_{\mathrm{prior}}$ and yields an exact tempered Bayesian factorization (Proposition B.2):

$$p_\theta(w \mid \mathrm{context}) \propto p_{\mathrm{prior}}(w)^{\lambda} L_{\mathrm{context}}(w) \approx p_{\mathrm{unigram}}(w)^{\lambda} L_{\mathrm{context}}(w)$$

where $L_{\mathrm{context}}(w) := \exp[(\bm{W}\bm{y}_{\mathrm{context}})_w]$ acts as an independently adjustable context-driven likelihood. Under this probabilistic reading, $\lambda$ is literally the exponent on the unigram prior: $0 < \lambda < 1$ softens the prior, $\lambda = 1$ recovers standard Bayesian updating, $\lambda > 1$ sharpens it, $\lambda = 0$ removes it, and $\lambda < 0$ inverts the prior ranking to suppress high-frequency tokens (an internal analogue of contrastive decoding or classifier-free guidance). Expanding $\hat{\bm{d}}_{\mathrm{prior}}$ in the standard neuron basis further confirms it is a distributed population code rather than a single neuron, subsuming previously reported token frequency neurons as actuators that write into $\bm{d}_{\mathrm{prior}}$.

**3. Inference-Time Prior Recalibration: Causally Steering Context vs. Prior Reliance**

To test whether $\lambda$ causally drives generation rather than merely correlating with uncertainty, the authors intervene at every generated token by multiplicatively rescaling only the prior component while holding $\bm{y}_{\mathrm{context}}$ fixed:

$$\bm{y}(\alpha) := \alpha \lambda \bm{d}_{\mathrm{prior}} + \bm{y}_{\mathrm{context}}$$

Setting $\alpha < 1$ attenuates the unigram prior to favor context-driven continuations, whereas $\alpha > 1$ amplifies it. Specificity is verified against magnitude-matched rescaling along a fixed random unit direction, as well as direct state patching at position 299 on WikiText ($\bm{y}(\lambda^*) = \bm{y} + (\lambda^* - \lambda_0)\bm{d}_{\mathrm{prior}}$) to confirm monotonic control over KL divergence to $\bm{p}_{\mathrm{unigram}}$.

### A Worked Example
Consider a GSM8K birthday-party cookie problem evaluated with Llama-3.2-3B-Instruct under greedy 8-shot CoT decoding. After the shared prefix "There are 4 friends", the unmodified model ($\alpha=1$) assigns the highest next-token probability to a high-frequency comma, followed by the frequent conjunction "and", while the context-specific token "invited" already holds 16% probability in a lower rank. Greedy decoding picks the comma, causing the model to divide the cookies among only the four friends and forget the host Aku (yielding the wrong answer, 18). Attenuating the prior to $\alpha=0.65$ suppresses the frequent punctuation and function tokens enough to lift "invited" to the top rank; the resulting continuation counts the host and arrives at the correct answer, 15. Lowering $\lambda$ thus does not inject new reasoning skill—it unmasks context-grounded deductions already present in the model's distribution.

## Key Experimental Results

### Main Results
Across 4 model families (Llama, Gemma, Qwen, Pythia) spanning 410M to 405B parameters, a single unembedding direction recovers the Pile unigram distribution (at 70% vocabulary coverage) with high log-space $R^2$ (0.749–0.915) and consistently low normalized KL ($\mathrm{nKL} \le 0.083$):

| Model | Log-Space $R^2$ | Normalized KL ($\mathrm{nKL}$) | Note |
|-------|-----------------|--------------------------------|------|
| Llama 3.2-1B | 0.859 | 0.0649 | 1B base |
| Llama 3.2-3B | 0.872 | 0.0561 | 3B base |
| Llama 3.1-8B | 0.856 | 0.0646 | 8B base |
| Llama 3.1-70B | 0.883 | 0.0698 | 70B base |
| Llama 3.1-405B | 0.915 | 0.0370 | Highest $R^2$ / lowest $\mathrm{nKL}$ |
| Gemma 3-1B | 0.774 | 0.0823 | Highest $\mathrm{nKL}$ |
| Gemma 3-4B | 0.833 | 0.0642 | 4B base |
| Qwen 2.5-1.5B | 0.806 | 0.0733 | 1.5B base |
| Qwen 2.5-3B | 0.814 | 0.0689 | 3B base |
| Pythia 410M | 0.749 | 0.0745 | Smallest model tested |
| Pythia 6.9B | 0.809 | 0.0558 | Largest Pythia tested |

On the first 1,536 GSM8K problems (greedy 8-shot CoT), sweeping $\alpha$ across nine instruction-tuned models (1B–12B) yields positive peak remaining-error reduction for every checkpoint, with Llama-3.2-3B-Instruct and Gemma-3-12B-Instruct reaching statistical significance under two-sided exact McNemar tests ($p < 0.05$, uncorrected for post-hoc peak selection):

| Model | Peak $\alpha$ | Baseline Acc. | Peak Acc. | Corr. / Broken | Error Red. (%) | $p$-value |
|-------|---------------|---------------|-----------|----------------|----------------|-----------|
| Llama 3.2 1B Instruct | 0.75 | 55.1% | 56.7% | 127 / 103 | $+3.5 \pm 2.2$ | 0.13 |
| Llama 3.2 3B Instruct | 0.65 | 87.7% | 89.4% | 66 / 39 | $+14.3 \pm 5.4$ | 0.011 |
| Llama 3.1 8B Instruct | 0.40 | 91.9% | 92.6% | 47 / 36 | $+8.9 \pm 7.3$ | 0.27 |
| Qwen 2.5 1.5B Instruct | 1.15 | 75.4% | 76.6% | 118 / 100 | $+4.8 \pm 3.9$ | 0.25 |
| Qwen 2.5 3B Instruct | 0.95 | 92.1% | 92.1% | 27 / 26 | $+0.8 \pm 6.0$ | 1.00 |
| Qwen3 8B (non-thinking) | 0.65 | 94.0% | 94.7% | 23 / 13 | $+10.9 \pm 6.5$ | 0.13 |
| Gemma 3 1B Instruct | 1.15 | 42.9% | 43.0% | 49 / 48 | $+0.1 \pm 1.1$ | 1.00 |
| Gemma 3 4B Instruct | 1.15 | 85.6% | 85.9% | 22 / 17 | $+2.3 \pm 2.8$ | 0.52 |
| Gemma 3 12B Instruct | 0.50 | 93.0% | 94.3% | 29 / 10 | $+17.8 \pm 5.8$ | 0.0034 |

### Ablation Study
Paired comparisons of late-context prior reliance $|\mathrm{mean}(\lambda)|$ (positions 250–299 over 200 WikiText passages) between base models and 13 reasoning/math post-trained variants show that 12 of 13 variants significantly lower prior reliance. Representative pairs across all four post-training recipes are summarized below:

| Base Model | Variant | Recipe | Base $|\mathrm{mean}(\lambda)|$ | Variant $|\mathrm{mean}(\lambda)|$ | Reduction (%) | Holm-adj. $p$ |
|------------|---------|--------|---------------------------------|------------------------------------|---------------|---------------|
| Llama 3.1 8B | R1-Distill Llama 8B | R1 Distillation | 0.17 | 0.036 | 79.1 | $7.4 \times 10^{-96}$ |
| Llama 3.1 70B | R1-Distill Llama 70B | R1 Distillation | 0.059 | 0.014 | 76.1 | $6.3 \times 10^{-12}$ |
| Qwen 2.5 1.5B | R1-Distill Qwen 1.5B | R1 Distillation | 0.98 | 0.49 | 50.1 | $4.0 \times 10^{-146}$ |
| Gemma 3 1B | Gemma 1B GRPO | GRPO RL | 0.82 | 0.44 | 46.7 | $9.5 \times 10^{-142}$ |
| Qwen 2.5 1.5B | Qwen 2.5 Math 1.5B | Math CPT | 0.98 | 0.59 | 39.9 | $1.3 \times 10^{-129}$ |
| Llama 3.2 3B | ThinkSFT 3B | Long-CoT SFT | 0.44 | 0.31 | 28.6 | $5.8 \times 10^{-169}$ |
| Llama 3.1 8B | SimpleRL Llama 8B | Verifiable RL | 0.17 | 0.13 | 23.4 | $3.8 \times 10^{-98}$ |
| Llama 3.2 3B | FineMath 3B | Math Web CPT | 0.44 | 0.49 | -11.8 | $6.3 \times 10^{-12}$ |

### Key Findings
- **Emergent and distributed representation**: Across Pythia checkpoints (410M–6.9B), $\mathrm{nKL}$ starts near the uniform null ($\approx 1$) at step 0 and drops by an order of magnitude within a few hundred to a few thousand steps, collapsing across sizes. In the standard neuron basis, the top-10 coordinates capture only 15–34% of $\|\hat{\bm{d}}_{\mathrm{prior}}\|_2^2$ in Llama/Pythia and 52–86% in Gemma/Qwen (with mixed signs), confirming a distributed population code rather than a single privileged neuron.
- **$\lambda$ tracks contextual information rather than token position**: On coherent WikiText passages, $\lambda$ decays rapidly to a model-dependent plateau (crossing below zero in Llama-3.1-70B). Token-shuffled passages remain heavily prior-dominated throughout, and splicing an unrelated passage at position 100 or 200 triggers an immediate upward spike in $\lambda$ followed by a second decay.
- **Scaling law exceeds random high-dimensional orthogonalization**: Late-context $|\lambda|$ in base models declines approximately as a power law of hidden dimension with exponent $-2.01 \pm 0.22$ (reported as $-2.0 \pm 0.2$ in the main text), far steeper than the matched random-direction null exponent of $-0.79 \pm 0.04$, approaching the null only at 405B scale.
- **Two-way link between reasoning and prior suppression**: Twelve of thirteen reasoning/math post-trained models reduce $|\lambda|$ by 2.5% to 79.1% (strongest under R1 distillation), while the sole increase occurs in FineMath-3B (-11.8%), which applies continued pretraining on math/educational text without reasoning-format supervision. Conversely, attenuating $\lambda$ at inference time improves GSM8K accuracy on Llama-3.2-3B-Instruct and Gemma-3-12B-Instruct, whereas amplification or matched random perturbations degrade performance.
- **Tokenizer-class bifurcation hints at prior hierarchies**: In larger Llama-3.1 models ($\ge 8\text{B}$), PCA of unembedding rows reveals two distinct frequency-graded arms separating leading-space full-word tokens ($\bm{d}_{\mathrm{fullword}}$) from sub-word tokens ($\bm{d}_{\mathrm{subword}}$), suggesting higher-order category-conditional priors.

## Highlights & Insights
- **Reframing representation degeneration as a Bayesian prior**: Rather than treating frequency-aligned principal components in embeddings as an anisotropy bug, this work proves they serve as the functional geometric substrate of a tunable unigram prior.
- **Zero-forward-pass recovery with a calibrated cross-model metric**: A single closed-form OLS fit on $\bm{W}$ recovers $\bm{d}_{\mathrm{prior}}$, and normalizing by $\beta$ turns the projection $\lambda$ into a dimensionless Bayesian exponent comparable across architectures and parameter scales.
- **Unifying mechanistic and decoding-time phenomena**: Token frequency neurons are unified as actuators writing into $\bm{d}_{\mathrm{prior}}$, while decoding-time prior subtraction (contrastive decoding, CFG) maps cleanly onto the $\lambda < 0$ regime that large models like Llama-3.1-70B learn automatically.
- **Practical diagnostic potential**: Tracking $\mathrm{nKL}$ from weights alone offers a cheap pretraining diagnostic for statistical acquisition, while per-token $\lambda$ provides a principled internal signal for detecting statistical-fallback hallucinations and tuning inference-time behavior.

## Limitations & Future Work
- **Scope of architectures and corpus approximation**: Experiments cover only dense, English-dominant decoder-only LLMs, leaving mixture-of-experts (MoE) and multilingual architectures untested; using `monology/pile-uncopyrighted` as a universal unigram proxy may diverge from proprietary pretraining mixes.
- **Final-layer-only definition of $\lambda$**: Both measurement and steering act solely on the final pre-unembedding state, leaving intermediate-layer circuits that write or suppress $\bm{d}_{\mathrm{prior}}$ across depth unmodeled.
- **Model-dependent steering gains and post-hoc selection**: Only 2 of 9 models achieve uncorrected $p < 0.05$ on GSM8K, Qwen2.5 models degrade under strong attenuation, and peak $\alpha$ values are chosen post hoc; future work should test broader reasoning benchmarks with held-out $\alpha$ calibration and formalize higher-order prior hierarchies.

## Related Work & Insights
- **vs Token Frequency Neurons (Stolfo et al., 2024)**: While Stolfo et al. locate individual MLP neurons that shift outputs toward or away from unigram frequencies via activation search, this paper shows the prior itself lives in the unembedding geometry as a distributed direction $\bm{d}_{\mathrm{prior}}$ recoverable without forward passes, subsuming those neurons as downstream writers.
- **vs Representation Degeneration (Gao et al., 2019; Mu & Viswanath, 2018)**: Earlier work viewed narrow frequency-graded embedding cones as a geometric pathology to remove; this paper demonstrates that the dominant frequency axis implements tempered Bayesian fallback under uncertainty.
- **vs Contrastive Decoding & Prior Subtraction (Li et al., 2023; Holtzman et al., 2021)**: Prior decoding methods subtract unigram or weak-model probabilities externally to boost diversity and accuracy; this framework shows that such suppression corresponds to $\lambda < 0$, occurs spontaneously in large models under rich context, and can be controlled internally via a single vector.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Connects unembedding frequency geometry directly to tempered Bayesian inference through a clean, closed-form one-dimensional decomposition.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Spans 4 model families, 410M–405B scale, training dynamics, 13 post-trained variants, and random controls, though downstream steering is limited to GSM8K with mixed cross-family significance.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp mathematical exposition and clear progression from geometric intuition to probabilistic identity and causal validation.
- Value: ⭐⭐⭐⭐⭐ Delivers a forward-pass-free diagnostic and a calibrated cross-model observable $\lambda$ with immediate relevance to interpretability, reasoning steering, and hallucination research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Towards interpreting any residual stream direction by scaling activation inversion](towards_interpreting_any_residual_stream_direction_by_scaling_activation_inversi.md)
- [\[ICLR 2027\] dattri-LLM: A Unified and Efficient Library for Training Data Attribution at LLM Scale](dattri-llm_a_unified_and_efficient_library_for_training_data_attribution_at_llm_.md)
- [\[ICLR 2027\] Causal and Interpretable Structures in LLM Compositional Tasks](causal_and_interpretable_structures_in_llm_compositional_tasks.md)
- [\[AAAI 2027\] The Direction-Radius Law](../../AAAI2027/interpretability/the_direction-radius_law.md)
- [\[ICLR 2026\] Learning to See Before Seeing: Demystifying LLM Visual Priors from Language Pre-training](../../ICLR2026/interpretability/learning_to_see_before_seeing_demystifying_llm_visual_priors_from_language_pre-t.md)

</div>

<!-- RELATED:END -->

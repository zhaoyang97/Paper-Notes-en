---
title: >-
  [Paper Note] Online Class Posteriors for Interpretable and Controllable Discrete Diffusion
description: >-
  [ICLR 2027][LLM (Other)][Discrete Diffusion] Tracks online class posteriors from conditional and unconditional discrete diffusion transitions to enable token-level interpretability and dynamic logical guidance (and/or/not), while formalizing the data-vs-marginal CFG mismatch.
tags:
  - ICLR 2027
  - "LLM (Other)"
  - Discrete Diffusion
  - Online Class Posterior
  - Logical Guidance
  - Classifier-Free Guidance
date: 2026-12-19
content_hash: e51d2b8ba13e2d90
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_nlp/online_class_posteriors_for_interpretable_and_controllable_discrete_diffusion/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_nlp/online_class_posteriors_for_interpretable_and_controllable_discrete_diffusion/) for clean math rendering, diagrams, and cross-venue search.

# Online Class Posteriors for Interpretable and Controllable Discrete Diffusion

**Conference**: ICLR 2027  
**arXiv**: [2611.03454](https://arxiv.org/abs/2611.03454)  
**OpenReview**: [https://openreview.net/forum?id=UKXQRoxbh5](https://openreview.net/forum?id=UKXQRoxbh5)  
**Code**: [https://github.com/Gianni-Van-de-Velde/Online-Class-Posteriors-for-Interpretable-and-Controllable-Discrete-Diffusion](https://github.com/Gianni-Van-de-Velde/Online-Class-Posteriors-for-Interpretable-and-Controllable-Discrete-Diffusion)  
**Area**: LLM (Other)  
**Keywords**: Discrete Diffusion Models, Online Class Posterior, Logical Guidance, Classifier-Free Guidance, Interpretable Generation  
**Web**: [https://en.papernotes.org/ICLR2027/llm_nlp/online_class_posteriors_for_interpretable_and_controllable_discrete_diffusion/](https://en.papernotes.org/ICLR2027/llm_nlp/online_class_posteriors_for_interpretable_and_controllable_discrete_diffusion/)  

## TL;DR
This paper tracks the class-conditional posterior $p_t(c\mid x_t)$ online during discrete diffusion sampling directly from conditional and unconditional model predictions, derives posterior-weighted `and`/`or`/`not` logical operators over discrete rate functions, and formalizes the data-level vs. marginal-level mismatch between discrete and continuous classifier-free guidance.

## Background & Motivation
Discrete Diffusion Models (DDMs) define a continuous-time Markov chain (CTMC) with instantaneous transition rate $R_t(x,y)$ directly over discrete token spaces, emerging as a strong competitor to autoregressive models in language and biological sequence generation thanks to bidirectional context and multi-token updates. Yet compared with the mature inference-time toolbox in continuous diffusion, guidance mechanisms for discrete diffusion remain rudimentary: standard discrete classifier-free guidance (CFG) pushes every trajectory with a constant scale throughout denoising, regardless of whether a trajectory actually needs steering, and offers no principled way to compose multiple conditional processes (such as satisfying either of two classes or actively avoiding an undesired class).

In continuous diffusion, both state-adaptive guidance and logical composition (`and`, `or`, `not`) hinge on the noisy class posterior $p_t(c\mid x_t)$, which estimates how likely the current state is to end up in class $c$. Discrete diffusion has lacked both an online estimator for this posterior and the corresponding logical operators over rate matrices. More subtly, standard discrete CFG is implemented by combining predicted logits and is widely assumed to be the direct discrete counterpart of continuous CFG, overlooking that noising convolution does not commute with multiplicative mixing.

Starting from the Markov transition likelihoods already evaluated during guided sampling, the authors show that the class posterior can be tracked iteratively without training any external classifier under both masking and uniform noise. Because discrete diffusion alters only a few tokens per step, each jump in the posterior maps directly to specific token transitions, providing token-level interpretability with no continuous analogue. **Core idea: track the online class posterior $p_t(c\mid x_t)$ via the cumulative log-likelihood ratio of conditional and unconditional discrete transitions, use it to weight exact `and`/`or`/`not` logical operators over discrete rate functions, and clarify the continuous-vs-discrete CFG gap through data-level versus marginal-level mixing.**

## Method

### Overall Architecture
The proposed framework operates purely at inference time on any pretrained conditional and unconditional discrete denoisers $p_\theta(x_1\mid x_t, c)$ and $p_\theta(x_1\mid x_t)$ under either masking or uniform corruption. At each denoising step $t-1 \to t$, the sampler accumulates the log-likelihood ratio of conditional versus unconditional transition kernels to update the online class posterior $p_t(c\mid x_t)$, yielding both token-level attribution traces and dynamic weights for composing conditional rate matrices into a joint rate $R_t^\Lambda$ for `or` and `not` gates, alongside data-level or marginal-level `and` composition.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Noisy State x_{t-1} &<br/>Cond. / Uncond. Predictors"] --> B["Online Class Posterior Tracking<br/>Accumulate Transition Log-Likelihood Ratio"]
    B -->|token-level attribution| C["Interpretable Posterior Trace<br/>Pinpoint Class-Committing Tokens"]
    B --> D["Posterior-Weighted Logical Operators<br/>or / Dynamic not Rate Composition"]
    A --> E["Data-Level vs. Marginal-Level CFG<br/>and Gate: Sum Logits vs. Sum Rates"]
    D --> F["Joint Transition Rate R_t^Λ<br/>Sample Next State x_t"]
    E --> F
```

### Key Designs

**1. Online Class Posterior Tracking: Classifier-free trajectory attribution with token-level interpretability**

To know which class a partially denoised discrete sequence $x_t$ is heading toward without training a separate noise-aware classifier, the method tracks the trajectory posterior $p(c\mid x_{0:t})$ iteratively using the conditional and unconditional transition probabilities already computed for guidance. Because forward noising is class-independent, the trajectory posterior equals the exact marginal posterior $p(c\mid x_t)$ whenever the transition kernel used for evaluation is memoryless and reversible—a property that always holds for masking diffusion (since unmasked tokens never change) and holds for uniform diffusion under a Markovian ancestral sampler.

$$\log p(c\mid x_{0:t}) = \log p(c\mid x_{0:t-1}) + \tau\big(\log p(x_t\mid x_{t-1}, c) - \log p(x_t\mid x_{t-1})\big) + \delta$$

Two regularizing hyperparameters stabilize the update on neural models: an inverse temperature $\tau < 1$ damps overconfident jumps, and an offset $\delta$ counteracts downward drift when conditional and unconditional models agree (near-zero log ratio) versus disagree (strongly negative log ratio). In practice on trained models, evaluating transition likelihoods with a Discrete Flow Matching (DFM) sampler proves more stable than the stochastic ancestral kernel despite breaking exact theoretical equality under uniform noise. Because discrete transitions flip individual tokens, single-step changes $\Delta\log p_c$ immediately identify which tokens commit the generation toward or away from a class.

**2. Posterior-Weighted Logical Operators: Exact `or` and prior-aware dynamic `not` gates over discrete rate matrices**

Static negative CFG pushes all trajectories away from an unwanted class with a fixed scale, which breaks down on modalities without negative prompting (such as images or protein sequences) and severely harms sample quality under strong class imbalance. By differentiating the target mixture marginal under the CTMC master equation $\mathrm{d}p_t/\mathrm{d}t = R_t p_t$, the authors show that additive mixing commutes with noising convolution, so data-level and marginal-level derivations yield identical discrete rate operators. The `or` gate averages conditional rates by their online posteriors, $R_t^{\text{or}} = \sum_{i=1}^N p(c_i\mid x_t) R_t^i$ (generalizing Flow Matching's datapoint-to-global construction to arbitrary class partitions), while the `not` gate subtracts the unwanted class from the unconditional marginal to produce a dynamically scaled repulsive rate:

$$R_t^{\text{not}} = R_t - \frac{p(c\mid x_t)}{1 - p(c\mid x_t)}\big(R_t^c - R_t\big)$$

The dynamic guidance scale $\frac{p(c\mid x_t)}{1-p(c\mid x_t)}$ stays near zero when a trajectory is unlikely to violate the constraint and grows sharply only when the undesired class becomes probable. Crucially, initializing the posterior from the class prior $p(c)$—rescaled in guidance-scale space via a single initial strength $s_0$ as $r\frac{p(c_i)}{1-p(c_i)}$—automatically applies stronger repulsion to majority classes and gentler repulsion to minority classes under one global hyperparameter setting.

**3. Data-Level vs. Marginal-Level CFG: Formalizing the multiplicative/additive mismatch in discrete guidance**

For multiplicative combinations (`and` and CFG), noising convolution and multiplication do not commute, creating two distinct processes depending on whether mixing occurs before or after noising. Mixing at the clean data level, $p_1^\Lambda(x_1) \propto \prod_i p_1(x_1\mid c_i)$, yields a denoiser that multiplies conditional token predictions (summing logits, plus a known forward-kernel correction $(1-N)\log p_t(x_t\mid x_1)$ needed for uniform-noise multi-class `and` that cancels out in CFG ratios)—which matches how discrete CFG is commonly implemented. Mixing at the noisy marginal level, $p_t^\Lambda(x_t) \propto \prod_i p_t(x_t\mid c_i)$, instead yields a direct sum of infinitesimal generators, $R_t^\Lambda = \sum_i R_t^i$ (an additive mixture of rate matrices / token probabilities), which is the true discrete analogue of continuous score-level CFG.

### A Worked Example
Consider masked language generation with LLaDA-8B on the Cognac development set (topic `alcohol`, tracking posteriors over `wine`, `brandy`, and `tequila`). Starting from a fully masked template, confidence unmasking reveals tokens step by step: neutral function words like `"a"` or `"the"` produce nearly identical conditional and unconditional transition likelihoods, leaving all posterior curves flat. As soon as `"wine"` ($\Delta\log p_c = +2.9$), `"variety"`, and `"red"` ($+0.6$) are unmasked mid-trajectory, the `wine` posterior surges and locks in well before denoising completes, yielding `"Cabernet Sauvignon is a type of red wine made from the Cabernet Sauvignon grape variety."` Conversely, under topic `beverage`, unmasking `"syrup"` ($-5.5$) or `"espresso"` ($-3.2$) immediately collapses the `wine` posterior, flagging early divergence from the sub-topic.

### Loss & Training
All proposed estimators and logical gates are training-free inference-time constructions. Base discrete diffusion models are trained with standard unweighted cross-entropy on clean tokens using a linear noise schedule and stratified $t \in [0,1]$ sampling (computed on masked positions for masking diffusion and all positions for uniform diffusion): MNIST uses a 7.6M-parameter DiT with AdaLN-Zero (length 784, vocab 256+mask, 200k steps, 128-step cosine sampler); antibody generation uses a 50M-parameter AMPLIFY bidirectional Transformer with AdaLN-Zero (length 256, vocab 27, 55.4M OAS95 human heavy chains across 7 IGHV families, 200k masking / 400k uniform steps, saturating by 32 linear steps); text experiments directly prompt LLaDA-8B-Instruct with neutral, positive, and negative prompts.

## Key Experimental Results

### Main Results
Evaluating the `not` gate on antibody sequence generation (OAS95 human heavy chains, 7 V-gene families where 3 majority families account for ~95% of data) via IgBLAST violation rate (Viol. $\downarrow$) and ESM-2 Fréchet Protein Distance (FPD $\downarrow$, 4096 samples):

| Method | Calibration Setting | Majority Viol. $\downarrow$ | Majority FPD $\downarrow$ | Minority Viol. $\downarrow$ | Minority FPD $\downarrow$ |
|--------|---------------------|-----------------------------|---------------------------|-----------------------------|---------------------------|
| Unconditional | - | 0.278 | 0.174 | 0.032 | 0.007 |
| Negative CFG | majority-calibrated | 0.013 | 0.104 | 0.002 | 0.326 |
| Negative CFG | minority-calibrated | 0.186 | 0.084 | 0.017 | 0.020 |
| **not gate (Ours)** | **single global setting** | **0.010** | **0.074** | **0.016** | **0.010** |

Evaluating the `not` gate on the Cognac text benchmark (LLaDA-8B, evaluated with WordNet + Qwen3-8B judge):

| Method | Correct (Other classes) $\uparrow$ | Violated (Class) $\downarrow$ | Invalid $\downarrow$ |
|--------|------------------------------------|-------------------------------|----------------------|
| Unconditional | $0.70 \pm 0.03$ | $0.23 \pm 0.03$ | $0.07 \pm 0.02$ |
| Prompted "not" | $0.79 \pm 0.03$ | $0.10 \pm 0.02$ | $0.11 \pm 0.02$ |
| Negative CFG (logit-space) | $0.81 \pm 0.02$ | $0.06 \pm 0.01$ | $0.13 \pm 0.02$ |
| **not gate (prob-space, Ours)** | **$0.79 \pm 0.03$** | **$0.08 \pm 0.02$** | **$0.14 \pm 0.02$** |

### Ablation Study
Online posterior classification accuracy across multi-class Cognac prompts (1000 samples per prompt) and prompt-pair ROC AUC comparison:

| Config / Task | Class Distribution | Metric | Note |
|---------------|--------------------|--------|------|
| Cognac ID 76 (`alcohol`) | wine 57%, brandy 18%, tequila 26% | 99.0% Acc | Argmax of online posterior accurately recovers generated sub-topic |
| Cognac ID 276 (`beverage`) | wine 55%, beer 28%, liqueur 17% | 95.1% Acc | >95% accuracy across three beverage subclasses |
| Cognac ID 353 (`liquor`) | gin 65%, brandy 23%, rum 12% | 95.2% Acc | Remains reliable under uneven sub-topic frequencies |
| Cognac ID 418 (`domestic animal`) | cat 16%, dog 84% | 95.6% Acc | High accuracy on imbalanced binary split |
| Prompt pair: Negative vs. Positive | Violated vs. correct detection | 0.94 ROC AUC | Significantly outperforms Negative vs. Neutral and Neutral vs. Positive ($p=0.05$) |

### Key Findings
- **Prior-weighted initialization solves severe class imbalance**: On antibodies, majority-calibrated static negative CFG ruins minority-class FPD (0.007 to 0.326), whereas minority-calibrated static CFG fails to suppress majority violations (0.186). The dynamic `not` gate achieves both the lowest FPD (0.074 majority / 0.010 minority) and low violation rates (0.010 / 0.016) with a single global hyperparameter setting.
- **Superior safety-quality Pareto front on MNIST**: Across `not(0)`, `not(1)`, and `not(2)`, the dynamic `not` gate consistently dominates static negative logit CFG in FID vs. violation rate (insensitive to $\tau \le 0.05$, fixed at $\tau=0.01$). Guidance strength peaks early and decays roughly exponentially, confirming that early pixel tokens largely determine the digit class.
- **Masking commits earlier than uniform noise**: Across synthetic, MNIST, and antibody tasks, masking diffusion accumulates posterior certainty and OvR AUC earlier because unmasked tokens are irreversible, while uniform diffusion defers class commitment by revising earlier tokens. On antibodies, only a few token flips suffice for near-perfect V-gene AUC.
- **Exactness vs. practical stability across samplers**: On analytically tractable synthetic sequences, ancestral transition likelihoods match exact Bayes posteriors and drive KL divergence to zero for `and`, `or`, and `not` under both noise types; on neural MNIST and OAS models, DFM transition likelihoods yield smoother trajectories and more stable empirical posteriors.

## Highlights & Insights
- **Native token-level interpretability in discrete diffusion**: Unlike continuous diffusion where posterior shifts are diffused across dense latent vectors, single-token flips let $\Delta\log p_c$ serve as a zero-cost attribution signal that pinpoints decisive tokens mid-generation (e.g., `cheddar` $+2.4$, `yogurt` $-6.8$).
- **Clarifying the discrete-vs-continuous CFG discrepancy**: Showing that standard discrete logit-CFG mixes data distributions while continuous score-CFG mixes marginals (whose discrete analogue is adding rate matrices) resolves a widespread misconception in discrete diffusion literature.
- **Prompt-free negative control across non-text modalities**: In biological sequence design and discrete visual generation where negative prompting is impossible, the prior-aware dynamic `not` gate transfers directly to avoiding undesired protein families, molecular motifs, or regulatory DNA elements without retraining.

## Limitations & Future Work
- **Reactive rather than anticipatory posterior updates**: As the authors note, the posterior updates only after a token transitions, meaning the `not` gate reacts after a class-committing token has already been unmasked rather than reshaping transition probabilities beforehand; an anticipatory formulation remains open.
- **Unexplored interaction with DLM decoding tricks**: How confidence unmasking, block decoding, and remasking interact with posterior calibration and logical operators is left for future study.
- **Extra hyperparameter tuning and low-noise OOD saturation**: Compared to single-parameter static negative CFG, the dynamic `not` gate introduces up to three hyperparameters ($\tau$, $\delta$, $s_0$), and on text where prompting or static negative CFG works comparably, the authors recommend static negative CFG for simplicity. Furthermore, at low noise levels, conditional marginals separate and off-class conditional models go out-of-distribution, causing posterior AUC to saturate halfway through denoising.

## Related Work & Insights
- **vs Koulischer et al. (2025a) / Skreta et al. (2025) / Alesiani et al. (2026) (Continuous posterior & logical guidance)**: Prior work derived dynamic negative guidance and logical operators for continuous score functions; this paper extends the framework to discrete CTMC rate matrices, uncovers token-level interpretability, and analyzes ancestral vs. DFM sampler history-independence.
- **vs Schiff et al. (2025) / Nisonoff et al. (2025) (Discrete CFG)**: Existing discrete guidance linearly combines conditional and unconditional logits; this work proves that logit addition corresponds to data-level multiplicative mixing and demonstrates that posterior-weighted dynamic `not` guidance outperforms static negative logit CFG under class imbalance.
- **vs Lipman et al. (2023) / Gat et al. (2024) (Flow Matching & Discrete Flow Matching)**: Flow Matching averages datapoint-conditioned rates by posterior probabilities to obtain global dynamics; the `or` gate here generalizes that conditional-to-global principle to arbitrary class partitions.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First systematic formulation of online class posteriors and `and`/`or`/`not` logical operators for discrete diffusion, paired with a sharp clarification of the discrete-vs-continuous CFG mismatch.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Validated across analytical synthetic data, MNIST, LLaDA-8B text, and 50M-parameter antibody sequences under both masking and uniform noise, though image experiments remain limited to MNIST.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp derivations, clear intuitions, well-chosen visualizations, and candid discussion of limitations and practical trade-offs.
- Value: ⭐⭐⭐⭐☆ Provides a unified, training-free theoretical and algorithmic foundation for interpretable and controllable discrete diffusion, with immediate utility in non-text discrete domains like protein design.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Learned Relay Representations for Forward-Thinking Discrete Diffusion Models](learned_relay_representations_for_forward-thinking_discrete_diffusion_models.md)
- [\[ICLR 2027\] Clock Diffusion: Efficient Semi-Autoregressive Continuous Diffusion Language Models](clock_diffusion_efficient_semi-autoregressive_continuous_diffusion_language_mode.md)
- [\[ICLR 2027\] On Trajectory-Aware Training for Masked Diffusion Language Models](on_trajectory-aware_training_for_masked_diffusion_language_models.md)
- [\[ICLR 2027\] Fine-Tuning Diffusion Language Models with Context Selection and Target Weighting](fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin.md)
- [\[ICLR 2026\] Unveiling the Potential of Diffusion Large Language Model in Controllable Generation](../../ICLR2026/llm_nlp/unveiling_the_potential_of_diffusion_large_language_model_in_controllable_genera.md)

</div>

<!-- RELATED:END -->

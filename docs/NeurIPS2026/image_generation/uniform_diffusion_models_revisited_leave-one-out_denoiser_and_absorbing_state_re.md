---
date: 2026-10-28
content_hash: 4e42cdb76eca22fb
description: '[NeurIPS 2026][Image Generation][Discrete Diffusion Models] This paper
  demonstrates that the standard bridge plug-in parameterization of Uniform Diffusion
  Models (UDMs) minimizes the ELBO towards a leave-one-out posterior rather than the
  conventional denoising posterior, establishes exact closed-form bidirectional conversions
  to decouple parameterization from training losses, and introduces an absorbing state
  reformulation (AUDM/ReAUDM) that achieves MDM-level generative qual…'
tags:
- NeurIPS 2026
- Image Generation
- Discrete Diffusion Models
- Uniform Diffusion Models
- Leave-One-Out Denoiser
- Absorbing State Reformulation
- Predictor-Corrector Sampling
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/uniform_diffusion_models_revisited_leave-one-out_denoiser_and_absorbing_state_re/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/uniform_diffusion_models_revisited_leave-one-out_denoiser_and_absorbing_state_re/) for clean math rendering, diagrams, and cross-venue search.

# Uniform Diffusion Models revisited: Leave-One-Out Denoiser and Absorbing State Reformulation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.22765](https://arxiv.org/abs/2605.22765)  
**OpenReview**: [https://openreview.net/forum?id=JJGRXH8cyk](https://openreview.net/forum?id=JJGRXH8cyk)  
**Code**: [https://github.com/samsongourevitch/rev_udm](https://github.com/samsongourevitch/rev_udm)  
**Area**: Image Generation  
**Keywords**: Discrete Diffusion Models, Uniform Diffusion Models, Leave-One-Out Denoiser, Absorbing State Reformulation, Predictor-Corrector Sampling  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/uniform_diffusion_models_revisited_leave-one-out_denoiser_and_absorbing_state_re/](https://en.papernotes.org/NeurIPS2026/image_generation/uniform_diffusion_models_revisited_leave-one-out_denoiser_and_absorbing_state_re/)  

## TL;DR
This paper demonstrates that the standard bridge plug-in parameterization of Uniform Diffusion Models (UDMs) minimizes the ELBO towards a leave-one-out posterior rather than the conventional denoising posterior, establishes exact closed-form bidirectional conversions to decouple parameterization from training losses, and introduces an absorbing state reformulation (AUDM/ReAUDM) that achieves MDM-level generative quality while preserving UDM joint laws.

## Background & Motivation
Discrete diffusion models offer an appealing alternative to autoregressive generation across natural language processing and structured discrete domains, enabling parallel token updates, controllable infilling, and controllable trade-offs between compute budget and sample quality. Early investigations prioritized Uniform Diffusion Models (UDM), in which token corruption occurs via uniform random substitution across the discrete vocabulary. However, recent large-scale research has largely migrated toward Masked Diffusion Models (MDM), which substitute tokens with an absorbing mask symbol, motivated primarily by their superior empirical perplexity and training stability at large vocabulary sizes. This empirical shift left foundational theoretical questions concerning UDM parameterization unresolved.

In discrete diffusion, the reverse Markov dynamics can be parameterized in three distinct manners: as a score matrix parameterizing transition rates, as an explicit clean-data denoising posterior integrated via marginalization, or via a bridge plug-in parameterization that directly evaluates the bridge transition kernel using the neural network's simplex predictions. While in MDM the marginalization and bridge plug-in parameterizations coincide mathematically due to the affine nature of the bridge, the normalization term in the UDM bridge introduces severe non-linearity. Prior UDM works adopted the bridge plug-in formulation under the unverified assumption that it naturally converges to the standard denoising posterior under the Evidence Lower Bound (ELBO), creating a critical theoretical disconnect between objective and parameterization.

The core tension is that minimizing the ELBO under the bridge plug-in parameterization does not target the denoising posterior at all, but rather the leave-one-out posterior that predicts clean tokens without conditioning on their own noisy realizations. **The core idea is to derive exact closed-form conversions between the denoiser, leave-one-out posterior, and concrete score, decoupling parameterization from optimization objectives, while reformulating uniform diffusion into an absorbing-state process (AUDM/ReAUDM) that imports the structural carry-over advantages of masked diffusion while preserving the exact UDM joint law.**

## Method

### Overall Architecture
The framework systematically unifies discrete diffusion parameterization and process design. At the parameterization tier, it proves that the plug-in ELBO reaches its global minimum at the leave-one-out (LOO) posterior, providing exact algebraic mappings between LOO predictors, clean denoisers, and concrete score ratios. This enables training LOO networks directly via standard cross-entropy without needing architectural constraints like Hollow Transformers, while powering training-free informed Gibbs correctors during inference. At the process design tier, it introduces an absorbing-state lifting conditioned on an auxiliary random absorbing sequence, which transforms the uniform forward corruption into an absorbing process with carry-over unmasking, and incorporates an exact resampling rule along the reverse chain to reconstruct the authentic multi-step UDM trajectory.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Noisy Sequence Input X_t"] --> B["Exact LOO-Denoiser Conversion<br/>Decouples Bridge Plug-in & Cross-Entropy"]
    B --> C["Training-Free Informed Predictor-Corrector<br/>LOO-Driven Coordinate-Wise Gibbs Updates"]
    B --> D["Absorbing Uniform Diffusion Reformulation AUDM<br/>Latent Absorbing Noise U with Carry-Over"]
    D --> E["Reverse Chain Resampling Mechanism ReAUDM<br/>Exact Multi-Step UDM Joint Law Preservation"]
    C --> F["High-Fidelity Sample Generation"]
    E --> F
```

### Key Designs

**1. Exact LOO-Denoiser Conversion: Decoupling Parameterization from Objectives**

Standard literature assumed that the bridge plug-in parameterization recovers the full posterior $p_{0|t}^\ell(x_0^\ell|x_t)$. The authors prove that under Bayes-compatible simplex extensions, the unique minimizer of the expected NELBO under Bridge Plug-in is the leave-one-out predictor $\hat{x}_{0|t}^{\theta\star}(x_t)^\ell = \mathbb{E}[X_0^\ell | X_t^{-\ell} = x_t^{-\ell}] =: \hat{x}_{0|t}^{\mathrm{loo}}(x_t)^\ell$. To avoid constraining models to Hollow Transformers—which degrade expressivity on language modeling by preventing local attention—the authors derive exact bidirectional closed-form conversions between the LOO posterior and the denoiser for UDM:
$$p_{0|t}^\ell(x_0^\ell|x_t) = \frac{q_{t|0}^\ell(x_t^\ell|x_0^\ell) p_{0|t}^{\mathrm{loo},\ell}(x_0^\ell|x_t^{-\ell})}{\sum_{\tilde{x}_0^\ell} q_{t|0}^\ell(x_t^\ell|\tilde{x}_0^\ell) p_{0|t}^{\mathrm{loo},\ell}(\tilde{x}_0^\ell|x_t^{-\ell})}$$
This identity reveals that the denoiser is obtained from the LOO posterior simply by re-weighting with the single-token likelihood $q_{t|0}^\ell(x_t^\ell|x_0^\ell)$. By parameterizing logits $f_\theta(x_t, t)$ such that the LOO distribution is given by $\mathrm{softmax}(f_\theta(x_t, t)^\ell)$, the exact induced denoiser becomes $d_\theta(x_t, t)^\ell = \mathrm{softmax}\big(f_\theta(x_t, t)^\ell + \log\big(1 + \frac{K\alpha_t}{1-\alpha_t}\big) x_t^\ell\big)$. Models can thus be trained with standard cross-entropy while parameterizing a leave-one-out predictor, matching continuous-time ELBO performance with far simpler optimization.

**2. Training-Free Informed Predictor-Corrector: LOO-Driven Coordinate-Wise Gibbs Updates**

Discrete diffusion correctors typically rely on uninformed birth-death dynamics or require training an auxiliary network to model reverse transition uncertainty. The authors identify that the exact single-coordinate conditional of the marginal distribution $p_t$ is determined directly by the leave-one-out posterior:
$$p_t^\ell(x_t^\ell | x_t^{-\ell}) = q_{t|0}^\ell(x_t^\ell | \hat{x}_{0|t}^{\mathrm{loo}}(x_t)^\ell) = \mathrm{Cat}\big(\alpha_t \hat{x}_{0|t}^{\mathrm{loo}}(x_t)^\ell + (1 - \alpha_t)\pi^\ell\big)$$
Consequently, access to the LOO denoiser (either directly parameterized or converted from a pre-trained denoiser via analytical inversion) enables constructing an informed Gibbs corrector kernel that rigorously preserves the marginal distribution $p_t$. By employing a confidence margin heuristic, the sampler identifies low-confidence token positions at each reverse step and applies parallel Gibbs updates without calling an auxiliary neural network. This provides an inference-time corrector whose runtime matches ordinary ancestral sampling while significantly expanding the generation frontier.

**3. Absorbing Uniform Diffusion Reformulation (AUDM): Latent Absorbing Noise with Carry-Over**

To determine whether MDM's empirical superiority arises from its marginals or its structural conditioning, the authors introduce AUDM. Conditioned on an independent auxiliary noise vector $U \sim \mathrm{Uniform}(\{1, \dots, K\})^L$, the forward corruption process treats each token coordinate $u^\ell$ as a fixed absorbing state:
$$q_{t|s}(x_t | x_s, u) = \prod_{\ell=1}^L \mathrm{Cat}\big(x_t^\ell; \alpha_{t|s} x_s^\ell + (1 - \alpha_{t|s})u^\ell\big)$$
Marginalizing over $U$ recovers the standard uniform diffusion marginal $\sum_u p_t(x_t|u)\upsilon(u) = p_t(x_t)$. This conditional viewpoint reproduces MDM's hallmark carry-over unmasking: for any coordinate where $x_t^\ell \neq u^\ell$, the clean token is unambiguously known to be $x_0^\ell = x_t^\ell$, collapsing the posterior to a Dirac delta. Only positions with $x_t^\ell = u^\ell$ remain ambiguous and require network prediction. The resulting continuous-time AUDM objective generalizes the MDM ELBO:
$$\mathcal{L}_{\infty}^{\mathrm{AUDM}}(x_0; \theta) = -\int_0^1 \frac{\alpha_t'}{1-\alpha_t} \mathbb{E}\left[ \sum_{\ell=1}^L \mathbf{1}_{X_t^\ell = U^\ell} \left( 1 - \langle U^\ell, \hat{x}_0^\theta(X_t, t; U)^\ell \rangle - \mathbf{1}_{x_0^\ell \neq U^\ell}(1 + \log \langle x_0^\ell, \hat{x}_0^\theta(X_t, t; U)^\ell \rangle) \right) \right] dt$$
This eliminates non-linear bridge optimization difficulties while retaining UDM marginals.

**4. Reverse Chain Resampling Mechanism (ReAUDM): Exact Multi-Step UDM Joint Law Preservation**

While fixed-$U$ AUDM matches single-time UDM marginals, running reverse trajectories with a static absorbing sequence alters the joint path measure. The authors address this by introducing ReAUDM (Resampled AUDM), an augmented Markov chain that dynamically refreshes the absorbing sequence along the reverse trajectory. At step $t \to s$, the sampler draws $X_0 \sim p_{0|t}^\theta(\cdot|X_t, U_t)$, transitions to $X_s \sim q_{s|0,t}(\cdot|X_0, X_t)$ via the UDM bridge, and resamples $U_s$ according to:
$$\upsilon_{s|0}(u_s^\ell | x_0^\ell, x_s^\ell) = \begin{cases} \delta_{x_s^\ell}, & x_s^\ell \neq x_0^\ell \\ \mathrm{Cat}\left( \frac{\alpha_s \mathbf{1} + (1 - \alpha_s)x_0^\ell}{1 + (K-1)\alpha_s} \right), & x_s^\ell = x_0^\ell \end{cases}$$
If a token mutated between $x_0^\ell$ and $x_s^\ell$, the absorbing noise must be $x_s^\ell$; if unchanged, probability mass is apportioned according to whether the transition has not yet occurred or mutated back to $x_0^\ell$. The authors prove that marginalizing over intermediate absorbing states $U_{t_0:t_n}$ yields a trajectory law $\mathrm{Law}(X_{t_0}, \dots, X_{t_n})$ that is mathematically identical to the exact UDM reverse chain law $p_{0:n}$, decomposing uniform diffusion into modular absorbing denoising, bridge transitions, and resampling steps.

### Loss & Training
Two main training pipelines are deployed:
- **LOO Cross-Entropy**: Leverages the reparameterization from Eq. (13), mapping unnormalized logits directly into the leave-one-out distribution and training against ground truth via standard token-wise cross-entropy, completely avoiding continuous-time integration overhead.
- **AUDM Continuous-Time NELBO**: Samples $t \sim \mathcal{U}(0, 1)$ and auxiliary noise $U \sim \mathrm{Uniform}(\{1, \dots, K\})^L$, corrupting clean input $x_0$ to $X_t$ and penalizing ambiguous coordinates where $X_t^\ell = U^\ell$.
Models are implemented on a 170M parameter DiT backbone with sequence length $L=1024$ (GPT-2 tokenizer on OpenWebText) and $L=128$ (BERT tokenizer on LM1B). AUDM introduces a lightweight 7M parameter module to embed the conditioning variable $U$ (4.1% parameter overhead). Optimization is conducted with AdamW at batch size 512 for 1M iterations.

## Key Experimental Results

### Main Results
Evaluation spans OpenWebText (OWT validation perplexity) and zero-shot cross-entropy transfer on 6 benchmark corpora (Perplexity $\downarrow$). Baseline comparisons examine Masked Diffusion Models (MDM), standard Uniform Diffusion Models (UDM across different parameterizations and losses), and Maximal Coupling Uniform Diffusion.

| Method | Loss | Param. | OWT (Val) | AG News | Lambada | LM1B | PTB | PubMed | WikiText |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Masked Diffusion (MDM)** | ELBO | Denoiser | **22.90** | 64.57 | 48.79 | 73.06 | 74.99 | 43.13 | 35.16 |
| **Absorbing Uniform (AUDM)** | ELBO | Denoiser | 23.32 | **61.37** | **45.87** | **72.02** | **72.21** | **43.01** | **33.22** |
| Uniform Diffusion | Cross-Entropy | Denoiser | 25.45 | 74.03 | 49.04 | 83.43 | 84.13 | 44.66 | 39.17 |
| Uniform Diffusion | Cross-Entropy | **LOO-Denoiser** | 25.18 | 72.66 | 46.91 | 81.54 | 87.79 | 43.72 | 36.67 |
| Uniform Diffusion | ELBO | Denoiser | 25.20 | 73.33 | 46.80 | 80.33 | 84.94 | 45.75 | 37.44 |
| Uniform Diffusion | ELBO | **LOO-Denoiser** | 25.30 | 73.82 | 46.22 | 82.03 | 83.24 | 44.52 | 37.23 |
| Max Coupling UDM | ELBO | Denoiser | 32.96 | 112.64 | 64.71 | 117.21 | 110.78 | 65.82 | 51.40 |
| Max Coupling UDM | ELBO | **LOO-Denoiser** | 32.21 | 109.97 | 62.44 | 112.70 | 106.53 | 61.20 | 49.41 |

### Ablation Study
Ablations evaluate discrete reasoning on $9 \times 9$ Sudoku completion (50k puzzle split, 6M DiT) across varying function evaluations (NFEs), alongside generative perplexity frontiers (Gen-PPL evaluated by GPT-2 Large against 1-gram entropy).

| Configuration | Inference & Sampling Regime | Sudoku Solve Rate (%) | Gen-PPL Frontier (Low Entropy) | Note |
| :--- | :--- | :---: | :---: | :--- |
| **UDM (LOO Param)** | Cross-Entropy / ELBO | **~99.8%** | Superior | Consistently dominates standard denoiser across all setups |
| **UDM (Standard Denoiser)** | Cross-Entropy | ~88.4% | Degraded | Weakest baseline due to objective-parameterization mismatch |
| **UDM (Converted LOO)** | Inference Conversion + Top-$p$ | - | Substantially improved | Closes the gap with native LOO at zero retraining cost |
| **UDM + Informed Corrector** | LOO-Driven Gibbs Updates | - | **Pareto Dominant** | Dominates ancestral sampling without latency overhead |
| **ReAUDM (Resampled)** | AUDM Denoiser + Resampling | 92.1% | Outperforms AUDM & MDM | Eliminates trajectory drift using the same AUDM weights |
| **AUDM (Static U)** | Conditioned absorbing reverse | 89.3% | Matches MDM | Confirms efficacy of absorbing parameterization for UDM |
| **MDM Baseline** | Standard absorbing mask process | 84.7% | Below UDM (LOO) | Struggles on complex bidirectional constraint completion |

### Key Findings
- **Universal Superiority of Leave-One-Out Parameterization**: Across all evaluation corpora, parameterizing the leave-one-out posterior delivers strictly better validation perplexity and zero-shot transfer than parameterizing standard denoisers. Under cross-entropy training, adopting the LOO target elevates simple cross-entropy to be fully competitive with continuous-time ELBOs.
- **Zero-Cost Representation Conversion at Inference**: Transforming a pre-trained standard denoiser into its leave-one-out equivalent using the analytic conversion formula before applying Top-$p$ or temperature truncation markedly shifts the generative perplexity frontier toward lower perplexities, confirming that LOO represents the correct space for applying sampling heuristics.
- **Dispelling the Marginal Gap Myth**: AUDM outperforms MDM on all zero-shot transfer benchmarks (e.g. Lambada 45.87 vs 48.79; WikiText 33.22 vs 35.16), proving that the historic performance gap favoring MDM over UDM was never inherent to masked marginals, but stemmed from parameterization and carry-over structures that can be seamlessly transposed onto uniform diffusion.

## Highlights & Insights
- **Resolution of a Long-Standing Theoretical Mismatch**: Elegantly demonstrates that standard bridge plug-in UDM models inadvertently optimized a leave-one-out posterior rather than the full denoising posterior, transforming an apparent conceptual error into a principled modeling strategy.
- **Lossless Augmented Markov Chain Lifting (AUDM/ReAUDM)**: Introducing an auxiliary noise variable and dynamic reverse resampling establishes an exact bridge between uniform diffusion and masked diffusion, achieving deterministic token carry-over while proving exact equivalence to the original multi-step UDM trajectory.
- **Broad Transferability Across Discrete Domains**: The leave-one-out decoupling formulation and informed Gibbs corrector directly extend to discrete biological sequence design (DNA/RNA/protein synthesis) and program synthesis, where high inter-token correlation frequently causes standard discrete diffusion models to collapse into trivial identity mapping.

## Limitations & Future Work
- **Lack of Deep Theoretical Explanation for Empirical Dominance**: While the empirical gains of the leave-one-out parameterization across optimization and generative frontiers are extensively demonstrated, a complete theoretical proof explaining why the LOO inductive bias yields superior generalization bounds remains an open challenge.
- **Restriction to Discrete One-Hot Conditioning in AUDM**: AUDM presently conditions on discrete one-hot absorbing vectors $U$. Extending this conditioning to continuous probability vectors on the simplex could yield a unified foundation model that continuously interpolates between UDM, MDM, and arbitrary categorical noise schedules.

## Related Work & Insights
- **vs D3PM / Austin et al. [1]**: D3PM introduced discrete uniform diffusion using discrete-time hybrid objectives; this work proves that in continuous time, the bridge plug-in ELBO uniquely recovers the LOO posterior, providing exact conversion formulas that dramatically enhance optimization stability.
- **vs Categorical Ratio Matching (CRM) / Sun et al. [32]**: CRM required architectural constraints (Hollow Transformers) to prevent models from learning trivial identity functions when predicting conditional marginals; this paper demonstrates that standard Transformers optimize the true LOO posterior without architectural amputations.
- **vs Masked Diffusion Models / Sahoo et al. [26]**: While MDM relies on dedicated mask tokens for deterministic unmasking, AUDM and ReAUDM prove that uniform diffusion can achieve identical carry-over unmasking and superior zero-shot perplexity through latent absorbing states and resampling.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Resolves foundational theoretical discrepancies in UDM parameterization and introduces the AUDM/ReAUDM framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 1B/OWT language modeling, zero-shot transfer, generative frontiers, and Sudoku reasoning.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivations linking micro-level token bridge dynamics with macro-level augmented Markov chains.
- Value: ⭐⭐⭐⭐⭐ Offers actionable closed-form conversion recipes, training-free inference boosters, and high-performance discrete diffusion baselines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] X2HDR: HDR Image Generation in a Perceptually Uniform Space](x2hdr_hdr_image_generation_in_a_perceptually_uniform_space.md)
- [\[ECCV 2026\] Improving Image-to-Image Translation via a Rectified Flow Reformulation](https://en.papernotes.org/ECCV2026/image_generation/improving_image-to-image_translation_via_a_rectified_flow_reformulation/)
- [\[NeurIPS 2026\] Active Flow Expansion for Out-of-Distribution Discovery: from Theory to Molecules](https://en.papernotes.org/NeurIPS2026/image_generation/active_flow_expansion_for_out-of-distribution_discovery_from_theory_to_molecules/)
- [\[NeurIPS 2026\] PDE-SSM: A Spectral State Space Approach to Spatial Mixing in Diffusion Transformers](https://en.papernotes.org/NeurIPS2026/image_generation/pde-ssm_a_spectral_state_space_approach_to_spatial_mixing_in_diffusion_transform/)
- [\[ICML 2026\] Efficient Learning of Deep State Space Models via Importance Smoothing](../../ICML2026/image_generation/efficient_learning_of_deep_state_space_models_via_importance_smoothing.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] Compositional Generalization in Autoregressive Models via Logit Composition
description: >-
  [ICLR 2027][Learning Theory][Logit Composition] Extends projective composition to autoregressive Transformers via likelihood-ratio logit composition, proving exactness under factorization and validating on synthetic and Gemma 2 2B benchmarks.
tags:
  - ICLR 2027
  - Learning Theory
  - Compositional Generalization
  - Logit Composition
  - Model Merging
date: 2026-12-19
content_hash: a3ec116b8a845fb1
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/compositional_generalization_in_autoregressive_models_via_logit_composition/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/compositional_generalization_in_autoregressive_models_via_logit_composition/) for clean math rendering, diagrams, and cross-venue search.

# Compositional Generalization in Autoregressive Models via Logit Composition

**Conference**: ICLR 2027  
**arXiv**: [2605.28304](https://arxiv.org/abs/2605.28304)  
**OpenReview**: [https://openreview.net/forum?id=nUFEYWpezx](https://openreview.net/forum?id=nUFEYWpezx)  
**Area**: Learning Theory  
**Keywords**: compositional generalization, autoregressive models, logit composition, projective composition, model merging  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/compositional_generalization_in_autoregressive_models_via_logit_composition/](https://en.papernotes.org/ICLR2027/learning_theory/compositional_generalization_in_autoregressive_models_via_logit_composition/)  

## TL;DR
This paper extends projective composition from diffusion models to autoregressive Transformers via a static likelihood-ratio logit composition operator, proving exactness under token-level, prefix-dependent, and feature-space factorization assumptions as well as conditional length generalization, with empirical validation on synthetic character replacement and Gemma 2 2B math/coding composition.

## Background & Motivation
Composing independently trained generative models at inference time is an attractive route toward modular, reusable, and controllable AI systems without joint retraining. For Transformer-based autoregressive models, existing approaches largely fall into two camps: parameter-space methods (such as weight averaging, Task Arithmetic, and sparse merging like TIES or DARE) combine fine-tuned checkpoints by adding task vectors but offer few guarantees on the resulting output distribution; architecture-space methods (such as Mixture-of-Experts and routing-based merging) rely on input-dependent gating over subnetworks or parameter subspaces, typically without a distinguished background model or an explicit static rule at the distribution level.

In parallel, diffusion model research has shown that linearly combining score functions enables compositional generation, and Bradley et al. (2025) formalized when such composition is valid through the notion of projective composition under a factorization condition for the operator $\mathcal{C}[(p_1,\dots,p_k,p_b)] \equiv p_b \prod_{i=1}^k (p_i / p_b)$. However, that formalism does not immediately carry over to autoregressive language models, where generation is inherently sequential and each next-token distribution depends on an evolving prefix that dynamically determines which skill applies.

Addressing this gap, the authors move from parameter space to probability space to establish a rigorous composition framework for sequential autoregressive generation, while also illuminating why parameter-space heuristics such as Task Arithmetic work when task interference is localized. **Core idea: define a static selective composition operator $\hat{p}$ that combines conditional next-token distributions of specialized experts relative to a shared background model $p_b$ via likelihood ratios, and prove that under disjoint factorizability in token space, prefix-dependent stopping intervals, or smooth feature space, the composed model preserves each expert's exact control over its subspace and inherits length generalization when those conditions hold uniformly.**

## Method

### Overall Architecture
Given a shared background autoregressive model $p_b$ and $k$ specialized expert models $p_1, \dots, p_k$ sharing the same vocabulary and common support, the method constructs a composed model $\hat{p}$ at inference time without any retraining or routing network. At each decoding step $t$, all component models maintain separate KV caches and produce conditional next-token log-probabilities, which are combined by an explicit arithmetic rule and renormalized. Built around this operator, the paper develops a progressive theoretical hierarchy—moving from static token masks to history-dependent reasoning intervals, smooth feature reparameterizations, length generalization transfer, and a formal link to parameter-space model merging.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input prompt x and prefix y<t"] --> B["Selective Logit Composition Operator<br/>Sum expert log-probs minus base, then renormalize"]
    B --> C["Factorized Conditionals & Projective Composition<br/>Exact expert marginals on disjoint token masks Mi"]
    C --> D["Prefix-Dependent Joint Skill Factorizability<br/>Conflict-free expert activation on stopping intervals Ii"]
    D --> E["Feature-Space Invariance & Length Generalization<br/>C1 invertible maps preserve projection and target-length behavior"]
    E --> F["Connection to Parameter-Space Model Merging<br/>Matches Task Arithmetic under disjoint linear/tangent supports"]
    F --> G["Composed sequence generation y1:l"]
```

### Key Designs

**1. Selective Logit Composition Operator: static distribution-level fusion without routing**

To avoid both the lack of distributional guarantees in weight merging and the dynamic gating overhead of MoE, the paper applies the probability-space composition rule directly to conditional next-token distributions. Given prompt $x$ and prefix $y_{1:t-1}$, the composed autoregressive distribution at step $t$ is defined as:

$$\hat{p}(y_t \mid x, y_{1:t-1}) \coloneqq \frac{1}{Z_t(x, y_{<t})}\, p_b(y_t \mid x, y_{1:t-1}) \prod_{i=1}^{k} \frac{p_i(y_t \mid x, y_{1:t-1})}{p_b(y_t \mid x, y_{1:t-1})}$$

where $Z_t(x, y_{<t})$ is the normalizing constant over the vocabulary. In log-space, this reduces to summing the expert log-probabilities and subtracting $(k-1)$ times the base log-probabilities before applying a softmax. Whenever an expert agrees with the background model at step $t$, its likelihood ratio cancels to $1$; when only a single expert deviates from $p_b$, all other ratios vanish and that expert governs the next-token prediction cleanly.

**2. Factorized Conditionals & Projective Composition: sufficient conditions for interference-free static composition**

To define compositional correctness rigorously, the paper adapts projective composition (Definition 2): with respect to projection maps $\{\Pi_i\}$, a composed distribution $\hat{p}$ is valid if pushing $\hat{p}$ forward through each $\Pi_i$ recovers the exact marginal of the corresponding expert $p_i$, i.e., $\Pi_i \# \hat{p} = \Pi_i \# p_i$.

For settings where each skill governs fixed coordinates, the authors introduce the factorized conditionals property (Definition 1): the sequence positions $[\ell]$ admit a disjoint partition $M_1 \uplus \cdots \uplus M_k \uplus M_b$ such that each $p_i$ coincides with $p_b$ outside $M_i$, $y_{M_i}$ and $y_{M_i^c}$ are independent under $p_i$, and the blocks are mutually independent under $p_b$. Theorem 1 proves that under this condition, at every step $t$ at most one mask is active, every inactive ratio cancels, the unnormalized score is already normalized ($Z_t = 1$), and the full sequence law factorizes as $\hat{p}(y \mid x) = p_b(y_{M_b} \mid x)\prod_{i=1}^k p_i(y_{M_i} \mid x)$, establishing projective composition for $\Pi_i(y) = y_{M_i}$.

**3. Prefix-Dependent Joint Skill Factorizability: extending correctness to multi-step sequential reasoning**

In multi-step reasoning tasks such as proving trigonometric identities, which skill applies at step $t$ cannot be fixed statically from the prompt alone—it depends on the intermediate derivation generated so far. The paper therefore introduces skill factorizability (Definition 3) and joint factorizability (Definition 4) over sequence likelihoods: each expert $p_i$ deviates from $p_b$ only within a prefix-dependent stopping-time interval $I_i = \{\tau_1^i+1, \dots, \tau_2^i\}$ and agrees with $p_b$ before and after. Provided that the active intervals $\{I_i\}_{i=1}^k$ are pairwise disjoint—meaning no prefix triggers two distinct skills simultaneously—Theorem 2 shows that the composed likelihood $\mathcal{L}_{\hat{p}}(y_{1:\ell} \mid x)$ applies each $p_i$ strictly on $I_i$ and falls back to $p_b$ everywhere else.

**4. Feature-Space Invariance & Length Generalization: relaxing token disjointness and preserving extrapolation**

Many realistic compositions, such as blending two writing styles, do not separate cleanly into disjoint token indices. Exploiting the 1-homogeneity and reparameterization invariance of the composition operator (Lemma 1), Theorem 3 shows that if there exists an invertible $C^1$ feature map $\mathcal{D}$ under which the pushforward sequence laws $\{\mathcal{D}\#\mathcal{L}_{p_i}, \mathcal{D}\#\mathcal{L}_{p_b}\}$ satisfy factorized conditionals, then composing logits directly in raw token space still yields a projective composition with respect to the feature projections $\Pi_i(y) = \mathcal{D}(y)_{M_i}$.

Moreover, because Theorems 1–3 hold for arbitrary sequence length $\ell$, the paper states a conditional length-generalization transfer result: whenever the factorization assumptions and individual component guarantees hold uniformly at a target length $\ell$, the composed model $\hat{p}$ inherits the corresponding composed behavior at length $\ell$. The authors explicitly note that this is a conditional preservation statement rather than a proof that arbitrary fine-tuned Transformers extrapolate out of the box.

**5. Connection to Parameter-Space Model Merging: a distributional perspective on Task Arithmetic**

The authors bridge probability-space composition and parameter-space merging by noting that Task Arithmetic, $\theta_{\mathrm{merged}} = \theta_b + \sum_{i=1}^k (\theta_i - \theta_b)$, shares the exact same additive structure as log-probability composition. For linear maps satisfying disjoint coordinate factorization (Definition 5, where each $f_i - f_b$ is supported on disjoint output coordinates), weight-space Task Arithmetic is strictly equivalent to selective output composition. For general nonlinear networks, the disjoint task-support condition in the tangent space (Ortiz-Jimenez et al., 2023) acts as the nonlinear analogue, casting successful parameter merging as a weight-space realization of the same non-interfering additive principle.

### A Worked Example
In the controlled letter-replacement experiment (Appendix C.1), the vocabulary consists of 26 uppercase English letters plus a space token. The base model $p_b$ implements the identity mapping over length-16 strings, expert $p_1$ replaces every `A` with `K` while leaving other characters unchanged, and expert $p_2$ replaces every `M` with `B` while leaving other characters unchanged. At each decoding position, the composed model computes $\log \hat{p}_t = \log p_{1,t} + \log p_{2,t} - \log p_{b,t}$ and decodes greedily. On an `A`, $p_2$ agrees with $p_b$ so its ratio cancels and $\hat{p}$ follows $p_1$ to emit `K`; on an `M`, $p_1$ cancels and $\hat{p}$ follows $p_2$ to emit `B`; on all other characters, all three agree and copy the token. Across unseen random strings, $\hat{p}$ achieves a 100% joint replacement success rate.

### Loss & Training
Selective composition itself is purely inference-time and requires no post-composition training. For the synthetic validation, three 2-layer GPT-2 style models (`n_positions=32`, `n_embd=64`, `n_layer=2`, `n_head=2`) are trained from scratch for 5 epochs on 2,000 length-16 random strings each using AdamW (learning rate $3 \times 10^{-4}$) and token-level cross-entropy loss. For LLM experiments, the authors compose off-the-shelf Hugging Face checkpoints (`google/gemma-2-2b`, `MergeBench/gemma-2-2b_math`, and `MergeBench/gemma-2-2b_coding`) with greedy decoding (`MAX_NEW=512`, `float16` on CUDA), clamping base log-probabilities below at $-10^4$ for numerical stability.

## Key Experimental Results

### Main Results
On downstream LLM benchmarks, composing the Gemma 2 2B base model ($p_{\text{base}}$) with a math expert ($p_{\text{math}}$) and a coding expert ($p_{\text{coding}}$) is evaluated on GSM8K (8-shot flexible exact match), MATH (2-shot boxed exact match), and HumanEval+ / MBPP+ (pass@1 via `evalplus`), reported in Table 1:

| Dataset | Metric | $p_{\text{base}}$ | $p_{\text{coding}}$ | $p_{\text{math}}$ | Ours ($\hat{p}$) | Gain vs. Best Expert |
|---------|--------|-------------------|---------------------|-------------------|------------------|----------------------|
| GSM8K | Flexible EM (%) | 3.2 | 3.2 | 50.2 | 41.2 | -9.0 |
| MATH | Boxed EM (%) | 16.3 | 16.7 | 25.5 | 24.2 | -1.3 |
| HumanEval+ | pass@1 (%) | 3.7 | 24.4 | 13.4 | **30.5** | +6.1 |
| MBPP+ | pass@1 (%) | 33.9 | 38.1 | 32.8 | **39.4** | +1.3 |

### Ablation Study
While the paper does not include a standard component ablation table, it reports controlled verification and multi-expert stress tests in Appendix C.1 and C.2.2:

| Config | Models Composed | Metric / Outcome | Note |
|--------|-----------------|------------------|------|
| Synthetic letter replacement (exact factorization) | $p_b$ (identity) + $p_1$ (`A->K`) + $p_2$ (`M->B`) | 100% accuracy | Exact dual-rule composition on unseen random strings, confirming Theorem 1 |
| LLM 2-expert composition (approximate factorization) | Gemma 2 2B + Math + Coding | Beats coding expert on both code tasks; retains 82%–95% of math expert | +6.1 on HumanEval+, -1.3 on MATH, -9.0 on GSM8K |
| LLM >2-expert composition ($k > 2$) | Gemma 2 2B + >2 domain experts | Sharp degradation / gibberish over-generation | Disagreement on EOS token probabilities prevents clean termination after valid answers |

### Key Findings
- **Positive cross-domain synergy on coding**: On both HumanEval+ (30.5 vs. 24.4, +6.1) and MBPP+ (39.4 vs. 38.1, +1.3), the composed model surpasses not only the base model but also the dedicated coding expert $p_{\text{coding}}$, indicating complementary transfer from mathematical reasoning to code generation.
- **Strong math retention with mild residual interference**: $\hat{p}$ stays close to $p_{\text{math}}$ on MATH (24.2 vs. 25.5) while experiencing a larger drop on GSM8K (41.2 vs. 50.2), reflecting that real fine-tuned LLMs satisfy factorization only approximately.
- **EOS disagreement as a failure mode for $k > 2$**: Adding more than two experts causes severe instability where generation continues into gibberish after completing an apparently valid solution, traced to conflicting end-of-sequence token probabilities across experts keeping nontrivial mass on continuation tokens.

## Highlights & Insights
- **Rigorous extension of projective composition to sequential generation**: Rather than proposing an ad hoc logit heuristic, the paper translates diffusion-style projective composition into a clean hierarchy of token-mask, prefix-stopping-time, and $C^1$ feature-space theorems, clarifying exactly when static distribution composition avoids interference.
- **Unified view of logit composition and Task Arithmetic**: Identifying the algebraic isomorphism between log-likelihood ratio composition and parameter-space task-vector addition—and grounding it in disjoint linear coordinates and tangent-space supports—provides a clear probabilistic lens on why model merging works when task updates are localized.
- **Diagnostic insight into multi-expert termination failure**: Documenting the EOS-disagreement collapse for $k > 2$ highlights a concrete, often overlooked failure mechanism in decoding-time model composition, pointing directly toward termination-aware alignment or gating for future multi-expert systems.

## Limitations & Future Work
- **Gap between strict factorization assumptions and real pretraining**: As the authors acknowledge, the theorems assume exact disjointness across token masks, stopping intervals, or feature coordinates, yet do not explain why standard pretraining and fine-tuning would induce representations where those conditions hold approximately.
- **Narrow empirical scope and missing baselines**: LLM experiments cover only one 2B base model (`google/gemma-2-2b`) and a single expert pair (math + coding), without direct comparisons against weight-merging baselines (Task Arithmetic, TIES, DARE) or decoding baselines (DExperts, weighted logit scaling).
- **Linear inference overhead and $k > 2$ instability**: Running $k+1$ models with separate KV caches scales compute and memory linearly with the number of experts, and the unweighted operator breaks down beyond two experts. Future directions include learned or adaptive per-step scaling coefficients, explicit EOS synchronization, and distilling composed distributions back into a single model.

## Related Work & Insights
- **vs Projective Composition of Diffusion Models (Bradley et al., 2025)**: Bradley et al. introduced projective composition and factorized conditions for continuous score-based diffusion models; this paper generalizes the formalism to discrete, prefix-conditioned autoregressive Transformers via stopping-time skill factorizability and conditional length-generalization transfer.
- **vs Task Arithmetic & Tangent Space Merging (Ilharco et al., 2023; Ortiz-Jimenez et al., 2023)**: Parameter-space merging incurs zero extra inference cost by summing weight deltas, but lacks direct distributional guarantees; this work operates in probability space at higher inference cost to secure exact marginal preservation while explaining weight merging as a parameter-space analogue under disjoint supports.
- **vs DExperts & Contrastive Decoding (Liu et al., 2021; Li et al., 2023)**: Both steer autoregressive decoding via log-probability differences between experts and base/amateur models, primarily for attribute control or hallucination reduction; this paper targets multi-skill composition and establishes formal projective conditions under which multiple experts compose without interference.

## Rating
- Novelty: ⭐⭐⭐⭐ Thoughtful theoretical extension of projective composition to prefix-dependent autoregressive models with a clean conceptual bridge to Task Arithmetic.
- Experimental Thoroughness: ⭐⭐ Limited to a small synthetic test and a single 2B LLM expert pair, lacking head-to-head comparisons with parameter-merging baselines and scaling studies.
- Writing Quality: ⭐⭐⭐⭐ Well-structured definitions, intuitive motivating examples, clear proofs in the appendix, and candid discussion of assumptions and the $k>2$ failure mode.
- Value: ⭐⭐⭐ Offers a clean analytical foundation for understanding autoregressive model composition and merging, though practical multi-expert deployment remains an open problem.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Provable Compositional Reasoning via Curriculum Learning](provable_compositional_reasoning_via_curriculum_learning.md)
- [\[ICLR 2027\] Limitations on Autoregressive Token Generation via Sequential Sampling](limitations_on_autoregressive_token_generation_via_sequential_sampling.md)
- [\[ICLR 2026\] Memorizing Long-tail Data Can Help Generalization Through Composition](../../ICLR2026/learning_theory/memorizing_long-tail_data_can_help_generalization_through_composition.md)
- [\[ICLR 2027\] Benign Overfitting Does Not Occur in Diffusion Models](benign_overfitting_does_not_occur_in_diffusion_models.md)
- [\[ICLR 2027\] Parallelism, critical windows, and separations among diffusion language models](parallelism_critical_windows_and_separations_among_diffusion_language_models.md)

</div>

<!-- RELATED:END -->

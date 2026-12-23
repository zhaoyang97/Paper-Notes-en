---
title: >-
  [Paper Note] Attention Sinks Induce Gradient Sinks: Massive Activations as Gradient Regulators in Transformers
description: >-
  [NeurIPS 2026][Learning Theory][Gradient Sinks] This paper investigates the interplay between attention sinks and massive activations from the perspective of backpropagation, showing that causal attention sinks induce localized gradient concentrations (gradient sinks) on the initial token, and that massive activations emerge adaptively via RMSNorm's inverse-norm Jacobian scaling to regulate this gradient pressure.
tags:
  - "NeurIPS 2026"
  - "Learning Theory"
  - "Gradient Sinks"
  - "Attention Sinks"
  - "Massive Activations"
  - "Pre-norm"
  - "Backpropagation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/attention_sinks_induce_gradient_sinks_massive_activations_as_gradient_regulators/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/attention_sinks_induce_gradient_sinks_massive_activations_as_gradient_regulators/) for clean math rendering, diagrams, and cross-venue search.

# Attention Sinks Induce Gradient Sinks: Massive Activations as Gradient Regulators in Transformers

**Conference**: NeurIPS 2026  
**arXiv**: [2603.17771](https://arxiv.org/abs/2603.17771)  
**OpenReview**: [https://openreview.net/forum?id=c49EUKrp1G](https://openreview.net/forum?id=c49EUKrp1G)  
**Paper**: [https://arxiv.org/abs/2603.17771](https://arxiv.org/abs/2603.17771)  
**Code**: [https://github.com/LARS-research/GradientSink](https://github.com/LARS-research/GradientSink)  
**Area**: Learning Theory  
**Keywords**: Gradient Sinks, Attention Sinks, Massive Activations, Pre-norm, Backpropagation  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/attention_sinks_induce_gradient_sinks_massive_activations_as_gradient_regulators/](https://en.papernotes.org/NeurIPS2026/learning_theory/attention_sinks_induce_gradient_sinks_massive_activations_as_gradient_regulators/)  

## TL;DR
This paper investigates the interplay between attention sinks and massive activations from the perspective of backpropagation, showing that causal attention sinks induce localized gradient concentrations (gradient sinks) on the initial token, and that massive activations emerge adaptively via RMSNorm's inverse-norm Jacobian scaling to regulate this gradient pressure.

## Background & Motivation
In Transformer-based large language models (LLMs), two recurring extreme-token phenomena frequently co-occur at the first token: attention sinks (AS), where initial tokens capture disproportionately large attention probability mass regardless of semantics, and massive activations (MA), where activations in the residual stream and MLP layers reach extreme numerical norms. Given their crucial implications for streaming inference via KV cache retention and activation quantization (e.g., W8A8, W4A16), prior studies have largely sought forward-pass explanations. For example, AS has commonly been framed as a "no-op" attractor under the sum-to-one constraint of softmax attention, while MA has been hypothesized to facilitate or sustain attention sink behavior.

However, modern open-source LLMs predominantly employ pre-norm architectures with RMSNorm. In pre-norm residual blocks, the attention and MLP sublayers operate strictly on normalized inputs. Consequently, forward attention and branch transformations depend almost entirely on directional representations rather than raw activation norms. This makes the emergence and persistence of extreme activation scales difficult to justify from a purely forward-pass perspective, leaving the underlying training dynamics of why massive activations consistently develop at sink tokens an unresolved puzzle.

This paper addresses the question by shifting the viewpoint to the backward pass. Under causal masking, all subsequent queries route attention mass back to early tokens; during backpropagation, the attention matrix is transposed, causing upstream loss signals from later tokens to funnel directly into the value pathway of the initial token, producing what the authors term a "gradient sink" (GS). **Core idea: attention sinks inevitably generate backward gradient concentrations (gradient sinks), and the inverse-norm attenuation of the RMSNorm Jacobian enables massive activations to emerge adaptively as local gradient regulators that absorb localized pressure and stabilize residual-stream gradient transport.**

## Method

### Overall Architecture
The paper establishes a theoretical and empirical loop connecting forward attention sinks, backward gradient sinks, RMSNorm inverse-norm compression, and the adaptive evolution of massive activations, culminating in the proposed V-scale intervention on the value pathway.

The analysis and intervention pipeline unfolds across three tightly connected tiers: first, dissecting the two-way routing mechanism of attention weights to demonstrate that the value pathway carries the dominant concentration of backpropagated gradients; second, proving that the operator norm of the Pre-RMSNorm backward Jacobian scales inversely with input RMS magnitude, positioning massive activations as protective gradient regulators; third, introducing the V-scale gradient valve along with a backward-only control between value projection and aggregation, which attenuates the localized sink gradient without perturbing the forward attention distribution.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Forward pass: Causal masked attention"] --> B["1. Gradient sink mechanism analysis<br/>Attention transpose funnels value-path gradients"]
    B --> C["2. RMSNorm inverse-norm compression<br/>Jacobian spectral bound scales inversely with input norm"]
    C --> D["3. V-scale gradient valve intervention<br/>Value-norm-driven adaptive gradient attenuation"]
    D --> E["4. Backward-only control validation<br/>Stop-gradient decouples forward values from backward Jacobian"]
```

### Key Designs

**1. Gradient sink mechanism analysis: Value-path concentration via attention transposition**
To formalize how forward attention sinks reappear during backward flow, the paper analyzes single-head attention value aggregation $y_t = \sum_{j \le t} a_{tj} v_j$. Applying the chain rule to the value state $v_s$ with respect to the loss $\mathcal{L}$ yields the exact identity:
$$
\nabla_{v_s} \mathcal{L} = \sum_{t=s}^{T-1} a_{ts} g_t
$$
where $g_t = \nabla_{y_t} \mathcal{L}$ denotes the upstream output gradient. When $s=0$ (the sink token), every subsequent position $t$ contributes substantial attention weight $a_{ts}$. Under the statistical decomposition $g_t = \mu + \varepsilon_t$, with column attention mass $M_s = \sum_{t=s}^{T-1} a_{ts}$ and second moment $S_s = \sum_{t=s}^{T-1} a_{ts}^2$, the conditional second moment of the value gradient is bounded by:
$$
M_s^2 \|\mu\|_2^2 \le \mathbb{E}_A \left[ \|\nabla_{v_s}\mathcal{L}\|_2^2 \right] \le M_s^2 \|\mu\|_2^2 + \sigma^2 S_s + \rho(M_s^2 - S_s)
$$
The coherent component scales quadratically with column attention mass $M_s^2$. Concurrently, key-path gradients involve projection differences and query bounds, whereas causal masking forces query gradients at the first position to be strictly zero ($\nabla_{q_0} \mathcal{L} = 0$). This explains why the first-token value gradient experimentally spikes 1–2 orders of magnitude above normal tokens, acting as the primary carrier of gradient sink pressure.

**2. RMSNorm inverse-norm compression: Large activations as adaptive gradient regulators**
To explain why intense gradient sinks do not destabilize the residual stream, the paper analyzes the backward mapping of Pre-RMSNorm. For $y = \mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\mathrm{rms}(x)}$ with $\mathrm{rms}(x) = \sqrt{\frac{1}{d}\|x\|_2^2 + \epsilon_{\mathrm{rms}}}$, the Jacobian is:
$$
J_{\mathrm{rms}}(x) = \frac{1}{\mathrm{rms}(x)} \operatorname{diag}(\gamma) \left( I - \frac{xx^\top}{d \cdot \mathrm{rms}(x)^2} \right)
$$
The operator norm of the Jacobian is rigorously bounded by:
$$
\|J_{\mathrm{rms}}(x)\|_{\mathrm{op}} \le \frac{\|\gamma\|_\infty}{\mathrm{rms}(x)}
$$
When branch gradients $g_y = \nabla_y \mathcal{L}$ are backpropagated into the residual stream via $\nabla_x \mathcal{L} = J_{\mathrm{rms}}(x)^\top g_y$, keeping residual-stream gradient norms below a target scale $\tau$ yields the sufficient condition $\mathrm{rms}(x) \ge \frac{\|\gamma\|_\infty}{\tau} \|g_y\|_2$. During training optimization, increasing the activation norm at the sink token allows the network to attenuate extreme incoming branch gradients through the Jacobian denominator, ensuring stable gradient transport along the residual stream.

**3. V-scale gradient valve intervention: Selective attenuation via value norms**
Leveraging the empirical observation that sink tokens exhibit unusually small value norms ($\|v_0\|_2 \ll \bar{\|v_t\|}_2$), the authors introduce a radial contraction mapping prior to value aggregation:
$$
\hat{v}_j = \phi(\|v_j\|_2^2) v_j, \quad \phi(r) = \frac{r}{r + C}
$$
where $C_{\ell,h} = d_{\mathrm{model}} \cdot d_{\mathrm{head}} \cdot \sigma^2 \exp(\theta_{\ell,h})$ is parameterized such that $\theta_{\ell,h}=0$ at initialization matches the expected squared value norm. The Jacobian of this map possesses eigenvalues $\lambda_\perp = \frac{r}{r+C}$ on the subspace orthogonal to $v$, and $\lambda_\parallel = \frac{r^2+3Cr}{(r+C)^2}$ along the radial direction $v$. When a sink token has a tiny norm $r \ll C$, the backward gradient is suppressed:
$$
\|\nabla_v \mathcal{L}\|_2 \lesssim \frac{3\|v\|_2^2}{C} \|\nabla_{\hat{v}} \mathcal{L}\|_2 \ll \|\nabla_{\hat{v}} \mathcal{L}\|_2
$$
Conversely, regular semantic tokens with $r \gg C$ experience eigenvalues close to 1, leaving their gradient transmission virtually unaffected.

**4. Backward-only control validation: Isolating backward dynamics from forward values**
To test whether the suppression of massive activations is directly driven by relieved backward gradient pressure rather than forward numerical alterations of $\hat{v}$, the authors construct a Backward-Only (BO) control using the stop-gradient operator:
$$
\hat{v}_{\mathrm{BO}} = \operatorname{sg}(v) + \phi(\|v\|_2^2)v - \operatorname{sg}(\phi(\|v\|_2^2)v)
$$
During forward execution, the scaled terms cancel out identically, yielding $\hat{v}_{\mathrm{BO}} \equiv v$, thus preserving exact mathematical equivalence with the baseline forward representation. During backpropagation, autodiff applies the Jacobian $J_\phi(v)$. This isolates backward gradient modulation as the sole active variable during training.

### Loss & Training
Models are pretrained using standard autoregressive cross-entropy loss $\mathcal{L}$ optimized by AdamW ($\beta_1=0.9, \beta_2=0.95$, weight decay 0.1) under a cosine learning rate schedule with 1,000 warmup steps. For V-scale models, the learnable parameters $\theta_{\ell,h}$ are optimized jointly with the backbone, introducing only one scalar parameter per attention head per layer.

## Key Experimental Results

### Main Results
The 1B baseline and full V-scale models were evaluated on the multi-key Needle-in-a-Haystack retrieval benchmark across 55 random evaluation seeds. Evaluations spanned native contexts (1,024 and 2,048 tokens) as well as YaRN-extended contexts (4,096 and 8,192 tokens) under unquantized bfloat16 and four post-training quantization schemes (SmoothQuant W8A8, BNB W4A16, GPTQ W4A16, AWQ W4A16).

| Quantization | Evaluated Contexts | Baseline 1B (Native / 8k) | V-scale 1B (Native / 8k) | Gain (8k Context) |
|---|---|---|---|---|
| bfloat16 (unquantized) | 1024 / 2048 / 4096 / 8192 | 67.96% / 65.04% / 48.00% / 48.32% | 73.88% / 71.64% / 56.16% / 62.00% | +13.68% |
| SmoothQuant (W8A8) | 1024 / 2048 / 4096 / 8192 | 64.44% / 61.64% / 45.76% / 48.96% | 71.64% / 69.60% / 52.88% / 57.64% | +8.68% |
| BNB (W4A16) | 1024 / 2048 / 4096 / 8192 | 66.16% / 61.60% / 42.72% / 47.56% | 74.04% / 70.56% / 55.88% / 62.60% | +15.04% |
| GPTQ (W4A16) | 1024 / 2048 / 4096 / 8192 | 66.20% / 63.00% / 45.20% / 46.72% | 67.88% / 65.56% / 51.16% / 58.96% | +12.24% |
| AWQ (W4A16) | 1024 / 2048 / 4096 / 8192 | 63.96% / 61.68% / 42.52% / 47.04% | 66.84% / 67.76% / 49.64% / 58.48% | +11.44% |

On standard zero-shot language modeling benchmarks, V-scale maintained comparable perplexity (Wiki ppl 22.84 vs 22.83, Lambada ppl 15.27 vs 15.91) while showing clear improvements on selective reasoning benchmarks: ARC-C accuracy increased from 24.91% to 27.05%, BoolQ accuracy rose from 51.38% to 56.27%, and COPA improved from 69.00% to 70.00%.

### Ablation Study
Ablation experiments evaluated gradient concentration and phenomenon decoupling on 0.3B models comparing the baseline, full V-scale, and the backward-only control:

| Config | Median Gradient Sink Ratio $R_{GS}(0)$ | Sink Rate ($\mathrm{Sink}_{s}^{\epsilon,\ell}$) | MLP Output Norm Drop | Decoupling Conclusion |
|---|---|---|---|---|
| 0.3B Baseline | 40.3 | ~1.0 (strong across layers) | Reference (extreme outliers present) | AS and MA strongly co-occur alongside severe GS |
| 0.3B V-scale (Full) | 5.6 | ~1.0 (preserved & slightly enhanced) | Substantial reduction (esp. token 0 MLP) | GS weakened, AS preserved, MA suppressed |
| 0.3B Backward-Only | 8.2 | ~1.0 (preserved across layers) | Substantial reduction (tracks Full model) | Backward gradient valve alone suppresses MA |

### Key Findings
- **Backward-only intervention is sufficient**: The Backward-Only control demonstrates that attenuating value-path gradients without modifying forward activations is sufficient to suppress massive activations during pretraining.
- **Attention sinks and massive activations are separable**: V-scale preserves or even slightly enhances attention sink rates across layers while suppressing massive activation norms, disproving the notion that MA is a necessary forward precursor for AS.
- **Robustness against coarse activation quantization**: Under strict calibrated static per-tensor W8A8 activation quantization, baseline retrieval collapses to near-zero accuracy due to severe clipping errors on outlier tokens, whereas V-scale retains robust retrieval performance.

## Highlights & Insights
- **Novel backward-pass causality**: Replaces traditional forward-pass hypotheses by identifying "gradient sinks" as the mechanistic origin of massive activations in Pre-norm Transformers, framing activation spikes as an adaptive gradient regulation response.
- **Clean counterfactual verification**: The stop-gradient backward-only formulation isolates backward dynamics from forward numerical changes, providing rigorous causal evidence.
- **Parameter-efficient gradient valve**: V-scale introduces only one scalar parameter per head and uses intrinsic value vector norms to selectively gate sink gradients without altering attention softmax geometry.

## Limitations & Future Work
- **Scope limited to dense autoregressive models**: Empirical and theoretical analyses focus on Pre-RMSNorm Llama-style dense decoder-only models; generalizability to Mixture-of-Experts (MoE) or multimodal architectures (e.g., VLMs) remains to be validated.
- **Mixed results on difficult single-needle templates**: Slight performance regressions were noted under certain single-needle retrieval settings combined with YaRN and AWQ W4A16, suggesting nuanced interactions between value scaling and positional interpolation.
- **Unexplored optimization interactions**: The impact of specialized tokenizer prefixes (e.g., explicit `<bos>`), data distributions, and second-order optimizer states on gradient sink formation warrants deeper exploration.

## Related Work & Insights
- **vs StreamingLLM (Xiao et al., 2024) & KVSink (Su et al., 2025)**: While they highlighted the forward utility of attention sinks and noted small sink value norms, this paper reveals the backward consequence of this structure—gradient sinks—completing the two-way mechanistic picture.
- **vs Massive Activations (Sun et al., 2024)**: While prior work treated massive activations as empirical outliers or forward drivers of attention sinks, this work shows that pre-norm architectures make forward explanations incomplete, resolving their emergence through RMSNorm backward dynamics.
- **vs Softpick (Zuhri et al., 2026) & Value-state Gating (Bu et al., 2025)**: Prior mitigation methods attempt to eliminate attention sinks via modified softmax or explicit architectural gates; V-scale selectively controls gradient sinks while keeping the beneficial attention sink behavior intact.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first backward-pass causal mechanism connecting attention sinks, gradient sinks, and massive activations.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous experiments covering 0.1B–1B scratch-trained models, 7B–9B open-source models, backward-only ablations, and extensive long-context quantization benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptional clarity with precise mathematical proofs, clean definitions, and disciplined empirical validation.
- Value: ⭐⭐⭐⭐⭐ Provides profound foundational insights into Transformer training dynamics and architectural design for outlier-free, quantization-friendly LLMs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Continuum Transformers Perform In-Context Learning by Operator Gradient Descent](../../ICLR2026/learning_theory/continuum_transformers_perform_in-context_learning_by_operator_gradient_descent.md)
- [\[NeurIPS 2026\] On the Convergence of Multicalibration Gradient Boosting](https://en.papernotes.org/NeurIPS2026/learning_theory/on_the_convergence_of_multicalibration_gradient_boosting/)
- [\[ICLR 2026\] Transformers Trained via Gradient Descent Can Provably Learn a Class of Teacher Models](../../ICLR2026/learning_theory/transformers_trained_via_gradient_descent_can_provably_learn_a_class_of_teacher_.md)
- [\[NeurIPS 2026\] In-Expectation Convergence of Stochastic Gradient Methods under Heavy-Tailed Noise](in_expectation_convergence_of_stochastic_gradient_methods_under_heavy_tailed_noi.md)
- [\[NeurIPS 2026\] Is $\sqrt{d}$ Separation Necessary for Gradient EM to Learn Gaussian Mixtures in High Dimensions?](https://en.papernotes.org/NeurIPS2026/learning_theory/is_sqrtd_separation_necessary_for_gradient_em_to_learn_gaussian_mixtures_in_high/)

</div>

<!-- RELATED:END -->

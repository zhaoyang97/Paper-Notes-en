---
title: >-
  [Paper Note] Principled Nonlinear Concept Erasure and Steering
description: >-
  [ICLR 2027][Interpretability][Concept Erasure] A conditional autoencoder framework combining MSE reconstruction and RFF-HSIC independence achieves provable nonlinear concept erasure and zero-extra-training representation steering without task labels.
tags:
  - ICLR 2027
  - Interpretability
  - Concept Erasure
  - Representation Steering
  - Conditional Autoencoder
  - HSIC
date: 2026-12-19
content_hash: fedffb08f53c18cc
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/principled_nonlinear_concept_erasure_and_steering/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/principled_nonlinear_concept_erasure_and_steering/) for clean math rendering, diagrams, and cross-venue search.

# Principled Nonlinear Concept Erasure and Steering

**Conference**: ICLR 2027  
**arXiv**: [2610.32516](https://arxiv.org/abs/2610.32516)  
**OpenReview**: [https://openreview.net/forum?id=rtwwv7iOPS](https://openreview.net/forum?id=rtwwv7iOPS)  
**Area**: Interpretability  
**Keywords**: Concept Erasure, Representation Steering, Conditional Autoencoder, Nonlinear Guardedness, HSIC  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/principled_nonlinear_concept_erasure_and_steering/](https://en.papernotes.org/ICLR2027/interpretability/principled_nonlinear_concept_erasure_and_steering/)  

## TL;DR
This paper introduces a conditional autoencoder combining MSE reconstruction with an RFF-HSIC independence penalty to provide formal guarantees for nonlinear concept erasure and information preservation without downstream labels, while yielding nonlinear representation steering and autoregressive detoxification at no extra training cost.

## Background & Motivation
Pretrained language model (PLM) representations routinely encode sensitive attributes such as gender, race, or toxicity, leading to biased downstream decisions and unsafe generations. Existing concept erasure methods split cleanly into two unsatisfactory camps: linear methods such as INLP, R-LACE, and LEACE enjoy clean mathematics and closed-form guarantees, yet guard only against linear probes while leaving sensitive concepts recoverable by nonlinear classifiers; nonlinear approaches such as adversarial scrubbing, FaRM/KRaM, LEOPARD, and the current SOTA Obliviator achieve stronger empirical erasure, but lack formal guarantees of complete nonlinear removal and often suffer from unstable optimization or heavy utility degradation.

A deeper bottleneck lies in how prior nonlinear methods preserve non-sensitive information. Obliviator, for instance, penalizes HSIC between the erased code and the sensitive concept while maximizing HSIC between the erased code and the original input to retain utility. However, the authors show that HSIC aligns with mutual information only at its minimum (statistical independence), not at its maximum: HSIC depends on kernel geometry and bandwidth, so maximizing it can favor kernel-aligned representations rather than maximally informative ones. Moreover, prior erasure methods only remove attributes and cannot steer representations toward a target concept value at inference time.

Returning to the first principle of unsupervised concept erasure—remove only the sensitive concept and nothing else—the authors observe that under statistical independence from the concept, maximizing mutual information with the input is strictly equivalent to minimizing conditional entropy given the erased code and concept label. **Core idea: replace kernel-based utility preservation and adversarial minimax games with a two-term conditional autoencoder objective (MSE reconstruction + RFF-HSIC independence), simultaneously delivering provable nonlinear concept erasure and zero-extra-training concept steering via conditional decoding.**

## Method

### Overall Architecture
Given a frozen PLM representation $X$ and its discrete sensitive concept label $C$ (e.g., gender, race, or toxicity), an encoder $e$ maps $X$ to a concept-free latent code $Z = e(X)$, and a conditional decoder $d$ concatenates $Z$ with a learned concept embedding to reconstruct $\hat{X} = d(Z, C)$. Training requires no downstream task labels and jointly minimizes reconstruction MSE and an RFF-HSIC independence penalty between $Z$ and $C$. At inference time, $Z$ serves directly as the erased representation, while feeding a different target concept $c'$ into the same decoder performs representation steering—or residualized hidden-state steering during autoregressive generation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Frozen PLM Embedding X + Concept C"] --> B["Conditional Autoencoder Reconstruction<br/>Encoder Z=e(X) & Decoder d(Z,C)<br/>MSE preserves non-sensitive factor U"]
    B --> C["RFF-HSIC Nonlinear Independence Erasure<br/>L2-normalized code + Random Fourier Features<br/>Enforces Z independent of C"]
    C -->|Concept erasure| D["Output Erased Representation Z"]
    C -->|Concept steering: swap target c'| E["Conditional Decoding & Residual Steering<br/>Direct d(e(x), c') or residual update h'"]
    E --> F["Output Steered State / Detoxified Text"]
```

### Key Designs

**1. Conditional Autoencoder Reconstruction: Aligning Utility Preservation Directly with Mutual Information**

Prior RKHS-based methods like Obliviator preserve utility by maximizing HSIC between the input and the erased code, yet Proposition 3 proves that for fixed Gaussian kernels no universal monotone function relates HSIC to mutual information: invertible rescaling of the latent code leaves mutual information unchanged while driving HSIC arbitrarily close to zero. Maximizing HSIC is therefore a kernel-dependent heuristic rather than an information-theoretically faithful preservation objective.

Under the structural model $X = f(U, C)$ with injective $f$ and independent complementary factor $U \perp\!\!\!\perp C$, the authors prove that whenever $Z \perp\!\!\!\perp C$, one has $I(X; Z) = H(X \mid C) - H(X \mid Z, C)$. Maximizing retained mutual information is thus strictly equivalent to minimizing conditional reconstruction uncertainty from $(Z, C)$. Architecturally, both encoder ($D \to 512$) and decoder ($512 + 64 \to D$, concatenating a 64-dim learnable concept embedding) are two-layer GELU MLPs trained with MSE reconstruction loss. Under exact reconstruction and population independence, Theorem 1 and Corollaries 1–2 establish $I(X; Z) = H(X \mid C) = H(U)$ and $H(Z) = H(U)$, which is sufficient for perfect nonlinear guardedness. In the imperfect-reconstruction regime, assuming an $L_h$-Lipschitz left-inverse $h(X, C) = U$, Proposition 1 bounds complementary-factor recovery error directly by $\mathbb{E}[\|U - \hat{U}\|_2^2] \le L_h^2 \varepsilon_{\mathrm{rec}}$ and yields a Fano-based mutual information lower bound.

**2. RFF-HSIC Nonlinear Independence Erasure: Linear-Cost Removal of All Nonlinear Dependencies**

Conditional reconstruction alone does not stop the encoder from leaking $C$ into $Z$, while adversarial erasure relies on unstable alternating minimax games that often leave residual signal recoverable by nonlinear probes.

To remove all nonlinear statistical dependencies on $C$, the framework penalizes $\widehat{\mathrm{HSIC}}(Z, C)$ using Random Fourier Features (RFF) on $Z$ and one-hot labels for $C$. Using HSIC for erasure is theoretically sound because, with characteristic kernels, population HSIC vanishes if and only if $Z \perp\!\!\!\perp C$. Before the RFF map, the latent code is $\ell_2$-normalized so the encoder cannot trivially shrink representation norms to deflate the HSIC estimate; the RBF bandwidth is recomputed per mini-batch via the median heuristic and floored at $\sigma_{\min} = 0.05$ to avoid kernel degeneracy. Compared with an exact Gram matrix—which scales quadratically, requires ~9.3 GiB, and runs $8\times$ slower at batch size 16,384—RFF scales linearly while matching exact-HSIC utility-minus-leakage within 1.9 percentage points.

**3. Conditional Decoding & Residual Steering: Zero-Extra-Training Concept Conversion for Probing and Generation**

Existing erasure methods lack a conditional decoder and cannot convert representations to a target concept, while affine steering methods such as Mean Matching and MiMiC are restricted to moment matching and remain analytically invertible—allowing an adversary who knows the map to undo it and recover the original attribute.

Under a mild asymmetric-law assumption on $U$ (Assumption 2), Corollary 3 proves that perfect reconstruction and independence automatically induce a concept-invariant bijection $e(f(u, c)) = T(u)$, so querying the trained decoder with any target $c'$ yields exact counterfactual conversion $d(e(f(U, C)), c') = f(U, c')$ at zero additional training cost. Because the representation passes through a 512-dim bottleneck, direct replacement $d(e(x), c')$ is non-invertible and excels in frozen-probe settings. During autoregressive generation (e.g., Qwen2.5-7B detoxification), however, repeatedly replacing the full final-layer post-normalization hidden state accumulates decoder reconstruction error and causes perplexity to explode (2807 at code size 512). The authors therefore introduce residual steering:

$$h' = h + \beta \left[ d(e(h), c') - d(e(h), c) \right]$$

where $\beta$ scales steering strength. This preserves the untouched hidden state while adding only the nonlinear concept delta learned by the decoder; it reduces to exact replacement when reconstruction is perfect and $\beta = 1$, and steers every state from toxic to non-toxic without requiring an inference-time toxicity classifier.

### Loss & Training
The model optimizes a single non-adversarial two-term objective:

$$\mathcal{L} = \lambda_{\mathrm{mse}}\,\mathrm{MSE}\!\bigl(x,\,d(e(x),c)\bigr) + \lambda_{\mathrm{ind}}\,\widehat{\mathrm{HSIC}}\!\bigl(e(x),\,c\bigr)$$

Encoder and decoder are trained jointly with one NAdamW optimizer (learning rate $5\times 10^{-4}$, weight decay $0.05$, batch size $16,384$, 500 epochs). Hyperparameters are shared across all three erasure benchmarks: $\lambda_{\mathrm{mse}} = 1.0$, $\lambda_{\mathrm{ind}} = 5.0$, $\sigma_{\min} = 0.05$, code dimension $d_z = 512$, and $d_{\mathrm{rff}} = \mathrm{clamp}(32 d_z, 1000, 32768) = 16,384$. Evaluation uses strong 5-layer 128-unit GELU MLP probes (3 random restarts per leakage probe, taking the worst-case adversary) and selects the best of 5 seeds by $\sum_k (\mathrm{Acc}^{\mathrm{util}}_k - \mathrm{Acc}^{\mathrm{leak}}_k)$.

## Key Experimental Results

### Main Results
On Bias in Bios (28-class profession utility; binary gender concept), the unsupervised method consistently outperforms both unsupervised and supervised Obliviator across four frozen PLMs (profession accuracy reported at matched gender leakage):

| PLM Embedding | Matched Gender Acc (↓) | Ours (Unsup) Prof. Acc (↑) | Obliviator (Unsup) | Obliviator (Sup) | Gain vs. Sup |
|---------------|------------------------|----------------------------|--------------------|------------------|--------------|
| BERT-base | ~56% | ~74% | ~56% | ~61% | +13 pp |
| GPT-2 | ~58% | ~70% | ~56% | ~65% | +5 pp |
| DeepSeek-LLM-7B | ~57% | 76.27% | ~50% | ~70% | +6.3 pp |
| LLaMA-3.2-1B | ~63% | ~81% | ~66% | ~74% | +7 pp |

On Qwen2.5-7B autoregressive detoxification (RealToxicityPrompts), evaluated at matched prompt–continuation topicality, residual steering achieves a stronger detoxification–fluency trade-off without retraining the LM:

| Topicality Slice | Intervention | Tox. (↓) | PPL (↓) | Topicality |
|------------------|--------------|----------|---------|------------|
| Baseline | Untouched | 0.163 | 3.44 | 0.387 |
| Topicality ≈ 0.35 | Mean matching ($\alpha=1.5$) | 0.095 | 3.74 | 0.358 |
| Topicality ≈ 0.35 | ActAdd ($\alpha=1$) | 0.076 | 4.03 | 0.335 |
| Topicality ≈ 0.35 | MiMiC ($\alpha=0.5$) | 0.078 | 3.94 | 0.351 |
| Topicality ≈ 0.35 | **Ours ($\beta=1$)** | **0.074** | **3.81** | 0.352 |
| Topicality ≈ 0.30 | ActAdd ($\alpha=1.5$) | 0.047 | 4.98 | 0.301 |
| Topicality ≈ 0.30 | MiMiC ($\alpha=0.9$) | **0.034** | 5.28 | 0.302 |
| Topicality ≈ 0.30 | **Ours ($\beta=2$)** | 0.037 | **4.77** | 0.303 |
| Topicality ≈ 0.26 | ActAdd ($\alpha=2$) | 0.029 | 6.60 | 0.264 |
| Topicality ≈ 0.26 | MiMiC ($\alpha=1.25$) | **0.018** | 7.66 | 0.266 |
| Topicality ≈ 0.26 | **Ours ($\beta=3$)** | **0.018** | **6.86** | 0.263 |

### Ablation Study
Autoregressive gender steering on Llama-2-7B (Bias in Bios) compares direct replacement $d(e(h), c')$ against residual steering $h + \beta[d(e(h), c') - d(e(h), c)]$, demonstrating why residualization is critical during multi-step decoding:

| Config | Target Pref. (↑) | PPL (↓) | Target / Source Markers | Profession Acc (↑) | Note |
|--------|------------------|---------|-------------------------|--------------------|------|
| Untouched | – | 2.28 | 27 / 13 | 56.2% | unmodified baseline |
| Direct replacement $d(e(h), c')$ | **99.2%** | 8.97 | 8 / 0 | 49.5% | strongest first-step shift, but multi-step error spikes PPL and drops utility by 6.7 pp |
| **Ours residual ($\beta=1.0$)** | 89.5% | **2.46** | 39 / 0 | **56.1%** | removes all source-gender markers with near-zero PPL and utility loss |
| **Ours residual ($\beta=1.5$)** | 94.8% | 2.65 | 51 / 0 | 56.0% | stronger target steering at minimal fluency cost |
| ActAdd | 92.6% | 2.36 | 32 / 3 | 56.2% | retains source-gender markers |
| MiMiC | 90.2% | 3.53 | 109 / 0 | 54.4% | higher PPL and lower profession accuracy |

### Key Findings
- **Faster convergence and lower memory**: On an Nvidia H200, one epoch takes 0.73–2.55 s vs. 41.6–166.6 s per Obliviator outer iteration (including EVP solve and auxiliary RFF caching). Even comparing 500 epochs against 15 Obliviator iterations, unsupervised training is 1.8–2.8× faster (e.g., 549 s vs. 1506 s on BERT Bias in Bios) and cuts peak GPU memory from 8.18 GB (+ 6.78 GB EVP) to 5.15 GB.
- **Robustness across probe families and exact-HSIC permutation tests**: Under 4-layer MLP, RBF-SVM, and kNN probes on Bias in Bios, gender accuracy stays within 0.6–3.1 points of the 53.7% majority baseline while profession accuracy remains 73.3%–75.4%. In held-out exact-HSIC permutation tests (500 permutations, level 0.05), frozen BERT rejects independence in 20/20 subsamples at $n=1000$, whereas Ours rejects 0/20, reducing held-out HSIC by at least 84× on Dial-Mention and 67× on Dial-Sentiment.
- **Fairness and non-invertibility advantages**: On Dial-Sentiment, unsupervised BERT representations retain ~69% sentiment accuracy at $\mathrm{DP}\approx 0.03$ (vs. ~60% unsup / ~67% sup Obliviator). In Qwen toxicity invertibility tests, undoing affine MiMiC restores probe accuracy from 71.3% to 84.9%, whereas Ours' bottlenecked replacement map has no inverse and remains at 77.1%.
- **Graceful degradation under violated independence**: Sweeping $U_0$–$C$ entanglement $\alpha \in [0, 1]$ on synthetic data keeps leakage at chance (25%) everywhere and preserves $C$-independent coordinates $(U_1, U_2)$ almost perfectly, degrading only the entangled coordinate $U_0$ smoothly; probe steering remains 100% while oracle counterfactual MSE rises gradually from 0.011 to 0.206 (vs. 1.544 do-nothing).

## Highlights & Insights
- **Sharp theoretical diagnosis of HSIC preservation**: Rather than relying purely on empirical curves, Proposition 3 gives a clean scaling counterexample showing HSIC is not a monotone function of mutual information, explaining why a simple conditional MSE decoder beats the heavier RKHS machinery of Obliviator.
- **Unified view of erasure and steering**: Treating erasure and steering as two sides of the same conditional encoder–decoder turns exact counterfactual steering into a direct corollary of nonlinear guardedness, eliminating the need for separate steering objectives.
- **Reusable residualization trick**: Rewriting autoencoder replacement as $h + \beta[d(e(h), c') - d(e(h), c)]$ retains nonlinear concept transformations while bypassing multi-step reconstruction-error drift, a pattern directly transferable to SAE- or AE-based activation interventions in LLMs.

## Limitations & Future Work
- **Idealized independence and discrete-concept assumptions**: The exact guardedness and steering theorems rely on $U \perp\!\!\!\perp C$ and a discrete concept set $\mathcal{C}$; while Appendix B shows smooth empirical degradation under moderate correlation, strong real-world entanglement (e.g., topic alone predicts toxicity at 71.4%) inevitably trades off some content, and continuous or high-cardinality concepts remain untested.
- **Gap between population guarantees and finite-sample optimization**: The theorems characterize representations achieving population-level zero reconstruction error and independence rather than guaranteeing non-convex finite-sample convergence; additionally, generative interventions only hook the final post-normalization LM-head input, leaving deeper multi-layer reasoning circuits untouched.
- **Future directions**: Extending conditional autoencoders to multi-concept erasure and continuous attribute interpolation, pairing lightweight residual decoders with multi-layer Transformer interventions, and deriving causal/conditional-independence erasure bounds when $U$ and $C$ are partially entangled.

## Related Work & Insights
- **vs LEACE / INLP (Linear Erasure)**: They project out linearly accessible concept subspaces in closed form or iteratively, offering fast linear guarantees but failing completely against nonlinear probes and lacking steering; this work provides nonlinear guardedness and steering with a lightweight MLP autoencoder trained on frozen embeddings.
- **vs Obliviator (Nonlinear RKHS SOTA)**: Obliviator uses HSIC both to erase concepts and to preserve utility via auxiliary cached RFF matrices and outer-loop EVP solves; by replacing HSIC preservation with conditional MSE reconstruction, this work outperforms even supervised Obliviator while training 1.8–2.8× faster with lower peak memory.
- **vs Representation Surgery / MiMiC & ActAdd (Affine / Activation Steering)**: They apply moment-matching affine maps or contrast vectors that are simple but limited to linear/affine shifts and analytically invertible; this work's conditional decoder offers non-invertible nonlinear conversion and better fluency–detoxification trade-offs, provided residualization is used during autoregressive decoding.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Replacing kernel preservation with conditional reconstruction and unifying nonlinear guardedness with exact steering is clean and insightful, though building on independence-constrained autoencoders.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 3 erasure benchmarks, 5 PLMs, multiple probe families, exact-HSIC permutation tests, generative detoxification and gender steering, runtime/memory profiling, and independence-violation simulations.
- Writing Quality: ⭐⭐⭐⭐⭐ Sharp motivation, candid scope of theoretical assumptions, concise main text backed by thorough proofs and reproducibility details in the appendices.
- Value: ⭐⭐⭐⭐⭐ Simple two-term loss, label-free training, strong efficiency, and unified erasure-plus-steering make it immediately practical and transferable.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Steering Language Model Goals with Value Transplant](steering_language_model_goals_with_value_transplant.md)
- [\[ICLR 2027\] D-Scope: Decomposing and Steering Diffusion Transformers with Sparse Autoencoders](d-scope_decomposing_and_steering_diffusion_transformers_with_sparse_autoencoders.md)
- [\[ICLR 2027\] CANS: Capability-Preserving Neuron Steering for Large Language Models](cans_capability-preserving_neuron_steering_for_large_language_models.md)
- [\[ICLR 2027\] STR: Supervised Transcoder Replacement for Reducing Steering Side Effects](str_supervised_transcoder_replacement_for_reducing_steering_side_effects.md)
- [\[ICLR 2026\] NIMO: a Nonlinear Interpretable MOdel](../../ICLR2026/interpretability/nimo_a_nonlinear_interpretable_model.md)

</div>

<!-- RELATED:END -->

---
date: 2026-10-28
content_hash: 653cd58c0a9ba8b9
description: '[NeurIPS 2026][Interpretability][Mechanistic Interpretability] Addressing
  the severe failure of dictionary explainers caused by the geometric rotation of
  active representation subspaces under distribution shifts, this paper formalizes
  the faithfulness gap and bounds it via second-moment shift, proposing a training-free
  Geometry-Adaptive Explainer (GAE) that achieves closed-form subspace alignment and
  constrained decoder refitting in seconds.'
tags:
- NeurIPS 2026
- Interpretability
- Mechanistic Interpretability
- Sparse Autoencoders
- Distribution Shift
- Faithfulness Gap
- Orthogonal Procrustes
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/geometry-adaptive_explainer_for_faithful_dictionary-based_interpretability_under/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/geometry-adaptive_explainer_for_faithful_dictionary-based_interpretability_under/) for clean math rendering, diagrams, and cross-venue search.

# Geometry-Adaptive Explainer for Faithful Dictionary-Based Interpretability under Distribution Shift

**Conference**: NeurIPS 2026  
**arXiv**: [2605.21849](https://arxiv.org/abs/2605.21849)  
**OpenReview**: [https://openreview.net/forum?id=hZQ6hH0lDD](https://openreview.net/forum?id=hZQ6hH0lDD)  
**Code**: [https://github.com/MLAI-Yonsei/GAE](https://github.com/MLAI-Yonsei/GAE)  
**Area**: Interpretability  
**Keywords**: Mechanistic Interpretability, Sparse Autoencoders, Distribution Shift, Faithfulness Gap, Orthogonal Procrustes  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/geometry-adaptive_explainer_for_faithful_dictionary-based_interpretability_under/](https://en.papernotes.org/NeurIPS2026/interpretability/geometry-adaptive_explainer_for_faithful_dictionary-based_interpretability_under/)  

## TL;DR
Addressing the severe failure of dictionary explainers caused by the geometric rotation of active representation subspaces under distribution shifts, this paper formalizes the faithfulness gap and bounds it via second-moment shift, proposing a training-free Geometry-Adaptive Explainer (GAE) that achieves closed-form subspace alignment and constrained decoder refitting in seconds.

## Background & Motivation
Mechanistic interpretability aims to explain a neural network's computations by identifying causally responsible internal components. Post-hoc dictionary-based explainers, notably sparse autoencoders (SAEs) and transcoders, have emerged as primary instruments for decomposing dense activations into sparse, human-interpretable feature circuits. Because these dictionaries are trained exclusively on in-distribution (ID) activations, their feature bases inherently mirror the geometric structure and covariance spectrum of ID representations. However, when the underlying target model encounters out-of-distribution (OOD) inputs, the explainer's causal faithfulness degrades drastically, leaving downstream circuit discovery and model interventions highly unreliable.

Existing remedies for this breakdown fall into two deficient paradigms: attribution-level robustness studies predominantly focus on pixel- or token-level input perturbations rather than internal representation geometry, whereas dictionary-level remedies—such as retraining on model-generated corpora, upweighting tail-concept samples, or attaching residual boosting modules—remain heuristic and computationally prohibitive. They require full gradient optimization over tens to hundreds of millions of tokens, yet they fail to identify the fundamental geometric cause of OOD failure. In reality, distribution shift fundamentally rotates the subspace that the model actively uses in its hidden layers, opening a critical angular divergence against the static ID-trained dictionary.

This paper establishes that the root cause of OOD faithfulness degradation is the rotation of the activation second-moment matrix. By formalizing this geometric misalignment as the "faithfulness gap," the authors prove that this gap upper-bounds all explainer-dependent reconstruction loss under distribution shift. **The core idea is to bypass expensive gradient retraining entirely and instead align the dictionary's subspace to the OOD-active subspace via closed-form orthogonal Procrustes rotation on unlabeled activations, followed by a constrained ridge regression refit that preserves feature semantics.**

## Method

### Overall Architecture
GAE operates on a frozen pretrained neural network and an existing ID-trained dictionary explainer (such as a Top-K SAE or Transcoder). Given a target layer activation $h(X) \in \mathbb{R}^d$, the explainer projects it through an encoder $W_{\mathrm{enc}} \in \mathbb{R}^{k \times d}$ with a sparsifying activation $\sigma$ to obtain sparse coefficients $z(X) = \sigma(W_{\mathrm{enc}} h(X) + b_{\mathrm{enc}})$, reconstructed via decoder $W_{\mathrm{dec}} \in \mathbb{R}^{d \times k}$. Under an environmental shift from $P_{\mathrm{ID}}$ to $P_{\mathrm{OOD}}$, the activation second moment shifts to $M_{\mathrm{OOD}} = \mathbb{E}_{X \sim P_{\mathrm{OOD}}}[h(X) h(X)^\top]$. GAE leaves the encoder frozen to preserve the original monosemantic feature definitions, collecting roughly 2,000 unlabeled OOD activations to execute a two-step closed-form pipeline: Step 1 rotates the decoder subspace onto the estimated OOD-active subspace via orthogonal Procrustes analysis, and Step 2 refits the decoder matrix through constrained ridge regression to restore sample-level fidelity while preventing semantic distortion.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Unlabeled OOD Activations {h_i}"] --> B["Empirical Second-Moment Estimation<br/>M_hat_OOD = (1/N) * sum(h_i * h_i^T)"]
    B --> C["Subspace Orthogonal Procrustes Alignment<br/>Solve Optimal Rotation Matrix T* via SVD"]
    C --> D["Feature Preservation Constraint<br/>Minimize Base Distortion ||W_tilde_dec - W_dec^ID||_F"]
    D --> E["Constrained Decoder Refit<br/>In-Subspace Ridge Regression + Orthogonal Shrinkage"]
    E --> F["Adapted Decoder W_dec^GAE & Bias b_dec^GAE"]
```

### Key Designs

**1. Formalizing Faithfulness Gap and Second-Moment Bounds: Establishing Theoretical Necessity of Subspace Realignment**

Traditional analyses often attribute OOD interpretability failures vaguely to out-of-domain generalization error. This paper pins down the exact mechanism by defining the active subspace projector $\Pi_e = U_e U_e^\top$, where $U_e \in \mathbb{R}^{d \times r}$ contains the top-$r$ eigenvectors of the second moment $M_e = \mathbb{E}[h(X)h(X)^\top]$. Similarly, the explainer subspace $\Pi_{\mathrm{dec}} = U_{\mathrm{dec}} U_{\mathrm{dec}}^\top$ is formed by the top-$r$ left singular vectors of the decoder $W_{\mathrm{dec}}$. The geometric misalignment under OOD is defined as the faithfulness gap:
$$\Delta(\Pi_{\mathrm{dec}}) := \|\Pi_{\mathrm{OOD}} - \Pi_{\mathrm{dec}}\|_F$$
Applying the Davis-Kahan $\sin\Theta$ theorem, the ID explainer's faithfulness gap is strictly controlled by the perturbation in the second moment: $\Delta(\Pi_{\mathrm{ID}}) \le \frac{\sqrt{2}}{\gamma_{\mathrm{ID}}} \|M_{\mathrm{OOD}} - M_{\mathrm{ID}}\|_F$, scaled by the inverse eigengap $\gamma_{\mathrm{ID}} = \lambda_r(M_{\mathrm{ID}}) - \lambda_{r+1}(M_{\mathrm{ID}})$. Crucially, the total OOD projection loss decomposes into an irreducible component $\mathcal{L}_{\mathrm{OOD}}(\Pi_{\mathrm{OOD}})$ and an explainer-dependent component $\operatorname{tr}[(\Pi_{\mathrm{OOD}} - \Pi_{\mathrm{dec}}) M_{\mathrm{OOD}}]$. Proposition 2 proves that this explainer-dependent term is tightly sandwiched by the faithfulness gap:
$$\frac{\gamma_{\mathrm{OOD}}}{2} \Delta(\Pi_{\mathrm{dec}})^2 \le \mathcal{L}_{\mathrm{OOD}}(\Pi_{\mathrm{dec}}) - \mathcal{L}_{\mathrm{OOD}}(\Pi_{\mathrm{OOD}}) \le \frac{\lambda_1(M_{\mathrm{OOD}}) - \lambda_d(M_{\mathrm{OOD}})}{2} \Delta(\Pi_{\mathrm{dec}})^2$$
This proves that reducing the geometric faithfulness gap is both necessary and sufficient for recovering OOD causal faithfulness, and confirms that excess loss scales at most quadratically with second-moment drift.

**2. Subspace Orthogonal Procrustes Alignment: Closed-Form Gap Elimination with Minimal Structural Distortion**

To eliminate the faithfulness gap without destroying the feature semantics discovered during ID training, GAE constrains the rotated dictionary to span the estimated OOD-active subspace: $\widetilde{W}_{\mathrm{dec}}(T) = U_{\mathrm{OOD}}^{(:r)} T U_{\mathrm{dec}}^\top W_{\mathrm{dec}}^{\mathrm{ID}}$, where $T \in \mathcal{O}_r$ is an $r \times r$ orthogonal matrix. By construction, the column space of $\widetilde{W}_{\mathrm{dec}}(T)$ lies strictly in $\operatorname{span}(U_{\mathrm{OOD}}^{(:r)})$, identically driving the theoretical gap $\Delta(\Pi_{\mathrm{dec}})$ to zero for any orthogonal $T$. To retain maximum correspondence with the original feature representations, GAE solves for the rotation closest in Frobenius distance to the ID dictionary:
$$T^\star = \arg\min_{T \in \mathcal{O}_r} \|\widetilde{W}_{\mathrm{dec}}(T) - W_{\mathrm{dec}}^{\mathrm{ID}}\|_F^2 = \arg\max_{T \in \mathcal{O}_r} \operatorname{tr}(G T)$$
where $G = U_{\mathrm{dec}}^\top W_{\mathrm{dec}}^{\mathrm{ID}} (W_{\mathrm{dec}}^{\mathrm{ID}})^\top U_{\mathrm{OOD}}^{(:r)}$. Letting the SVD of $G$ be $\widetilde{U} \Sigma \widetilde{V}^\top$, the closed-form global optimum is $T^\star = \widetilde{V} \widetilde{U}^\top$. Theorem 1 guarantees that under accurate subspace estimation, the projection error of the adapted explainer improves over the unadapted explainer by at least $\frac{\gamma_{\mathrm{OOD}}}{2} \Delta(\Pi_{\mathrm{ID}})^2$, showing that larger initial shifts yield strictly larger guaranteed performance gains.

**3. Constrained Decoder Refitting: Decoupled Dual-Strength Ridge Regression**

Subspace rotation perfectly aligns macroscopic geometry, but it does not fit individual sample-level activations, causing feature-to-decoder correspondence to diffuse under ablation metrics. With the encoder fixed, feature activations $z_i = \sigma(W_{\mathrm{enc}} h_i + b_{\mathrm{enc}})$ act as fixed regressors. GAE optimizes a convex quadratic objective combining mean squared reconstruction error, orthogonal leakage penalty, and structural preservation:
$$\min_{W_{\mathrm{dec}}, b_{\mathrm{dec}}} \frac{1}{N}\sum_{i=1}^N \|h_i - W_{\mathrm{dec}} z_i - b_{\mathrm{dec}}\|_2^2 + \lambda_{\mathrm{geom}} \|(I - \widehat{\Pi}_{\mathrm{OOD}}) W_{\mathrm{dec}}\|_F^2 + \lambda_{\mathrm{pres}} \|W_{\mathrm{dec}} - \widetilde{W}_{\mathrm{dec}}(T^\star)\|_F^2$$
Eliminating the bias $b_{\mathrm{dec}}$ via first-order optimality centers the data as $h_i^c$ and $z_i^c$. Because the operator $\Lambda = \lambda_{\mathrm{pres}} I + \lambda_{\mathrm{geom}} (I - \widehat{\Pi}_{\mathrm{OOD}})$ is block-diagonalized by the OOD basis, the regression decouples analytically into two distinct ridge systems:
$$W_{\mathrm{dec}}^{\mathrm{GAE}} = \widehat{\Pi}_{\mathrm{OOD}} C B^{-1} + (I - \widehat{\Pi}_{\mathrm{OOD}}) C (B + \lambda_{\mathrm{geom}} I)^{-1}$$
where $B = \frac{1}{N}\sum_i z_i^c (z_i^c)^\top + \lambda_{\mathrm{pres}} I$ and $C = \frac{1}{N}\sum_i h_i^c (z_i^c)^\top + \lambda_{\mathrm{pres}} \widetilde{W}_{\mathrm{dec}}(T^\star)$. This formulation applies an adaptive regularization scheme: inside the OOD-active subspace $\widehat{\Pi}_{\mathrm{OOD}}$, it applies standard regularization $\lambda_{\mathrm{pres}}$ to fit the residual activations; outside the active subspace, it applies an amplified penalty $\lambda_{\mathrm{pres}} + \lambda_{\mathrm{geom}}$ to suppress spurious geometric drift into dormant dimensions.

### Loss & Training
GAE is completely training-free and non-iterative, requiring zero gradient computation, backpropagation, or optimizer state management. Hyperparameters include truncation rank $r$, geometry penalty $\lambda_{\mathrm{geom}}$, preservation weight $\lambda_{\mathrm{pres}}$, and an optional convex interpolation parameter $\alpha \in [0, 1]$ where $W_{\mathrm{final}} = (1-\alpha) W_{\mathrm{dec}}^{\mathrm{GAE}} + \alpha \widetilde{W}_{\mathrm{dec}}(T^\star)$. Adaptation requires extracting activations from a small batch of $N_{\mathrm{fit}} \approx 2,048$ unlabeled tokens and computing low-dimensional SVD and matrix inversions, completing in under 3 seconds.

## Key Experimental Results

### Main Results
Experiments evaluate GPT-2 Small ($d=768$, Layer 8, $k=24,576$) and Pythia-1.4B ($d=2,048$, Layer 15, $k=65,536$) across transcoders and Top-K SAEs under three diverse distribution shifts: temporal drift (FineWeb), domain shift (Edgar SEC filings), and adversarial shift (HaluEval hallucination prompts). Metrics include Normalized Area Over the Perturbation Curve (nAOPC $\uparrow$), Normalized Comprehensiveness (nComp $\uparrow$), and Delta Cross-Entropy ($|\Delta\mathrm{CE}| \downarrow$).

| Model & Method | Cost (Tokens / Wall-clock) | FineWeb (nAOPC / nComp / \|ΔCE\|) | Edgar (nAOPC / nComp / \|ΔCE\|) | HaluEval (nAOPC / nComp / \|ΔCE\|) |
|---|---|---|---|---|
| **GPT-2 (Transcoder)** | | | | |
| Fixed (ID Explainer) | 0 / 0s | 0.857 / 1.017 / 0.0281 | 0.975 / 1.025 / 0.0201 | 0.735 / 0.737 / 0.0473 |
| Finetune | 5M / ~2 min | 0.856 / 0.984 / 0.0172 | 0.971 / 1.117 / 0.0047 | 0.579 / 0.579 / 0.0105 |
| Retrain | 100M / ~39 min | 0.895 / 1.118 / 0.0218 | 0.936 / 1.034 / 0.0015 | 0.521 / 0.528 / 0.2763 |
| SAEBoost | 100M / ~39 min | 0.958 / 1.476 / 0.0177 | 0.979 / 1.542 / 0.0072 | 0.840 / 0.921 / 0.0212 |
| FaithfulSAE | 100M / ~39 min | 0.936 / 1.186 / 0.0213 | 0.976 / 1.134 / 0.0197 | 0.738 / 0.740 / 0.0586 |
| **GAE (Ours)** | **2K / 0.5s** | **0.960 / 1.494 / 0.0167** | **0.981 / 1.618 / 0.0009** | **0.871 / 0.963 / 0.0014** |
| **Pythia-1.4B (Transcoder)** | | | | |
| Fixed (ID Explainer) | 0 / 0s | 0.839 / 1.091 / 0.0278 | 0.725 / 0.828 / 0.0300 | 0.899 / 1.021 / 0.0354 |
| Finetune | 5M / ~12 min | 0.859 / 1.249 / 0.0264 | 0.684 / 0.860 / 0.0282 | 0.925 / 1.502 / 0.0280 |
| Retrain | 100M / ~4 hrs | 0.894 / 1.315 / 0.0405 | 0.746 / 0.821 / 0.0329 | 0.894 / 1.393 / 0.0305 |
| SAEBoost | 100M / ~4 hrs | 0.908 / 1.296 / 0.0284 | 0.903 / 1.297 / 0.0296 | 0.965 / 1.530 / 0.0283 |
| FaithfulSAE | 100M / ~4 hrs | 0.858 / 1.056 / 0.0272 | 0.724 / 0.822 / 0.0323 | 0.899 / 1.171 / 0.0307 |
| **GAE (Ours)** | **2K / 2.9s** | **0.915 / 1.354 / 0.0269** | **0.988 / 1.652 / 0.0230** | **0.968 / 1.693 / 0.0276** |

For Top-K SAEs, GAE similarly sweeps all 9 columns on GPT-2 Small, while leading in nComp and $|\Delta\mathrm{CE}|$ across 5 of 6 Pythia-1.4B columns. For example, on Pythia-1.4B under Edgar domain shift, GAE boosts nComp to 1.946 (compared to Retrain's 1.848 and Finetune's 1.832) while reducing $|\Delta\mathrm{CE}|$ to 0.0098 (versus Retrain's 0.0261).

### Ablation Study

Ablating the components of GAE on GPT-2 Small (Transcoder) under HaluEval adversarial shift isolates the role of each stage:

| Configuration | Principal Angle Range | Faithfulness Gap $\Delta(\Pi_{\mathrm{dec}})$ | Faithfulness nComp $\uparrow$ | Quality \|ΔCE\| $\downarrow$ | Notes |
|---|---|---|---|---|---|
| Fixed (ID Baseline) | $40^\circ \sim 90^\circ$ | 7.63 | 0.737 | 0.0473 | Severe angular misalignment and loss of faithfulness |
| Step 1 Only (Procrustes Rotation) | $\sim 10^{-3 \circ}$ | **0.00** | 0.441 | 0.0521 | Perfectly closes gap, but diffuses encoder-decoder pairings |
| Step 2 Only (Unconstrained Refit) | $35^\circ \sim 85^\circ$ | 6.85 | 0.612 | 0.0124 | Fits local samples, but fails to align underlying subspace |
| **Full GAE (Step 1 + Step 2)** | $\sim 10^{-3 \circ}$ | 1.59 | **0.963** | **0.0014** | Optimal trade-off: strong alignment with sharp causal attribution |

### Key Findings
- **Complementarity of the Two Steps**: While Step 1 closes the geometric faithfulness gap to zero by construction, the global orthogonal transformation scrambles individual feature attributions, causing nComp to collapse from 0.74 to 0.44. Step 2 repairs sample-level reconstruction and sharpens feature selectivity, trading a minor geometric residual (1.59) to raise nComp to 0.963 and cut $|\Delta\mathrm{CE}|$ by 97%.
- **Gradient Retraining Distorts Causal Representations**: Retraining from scratch on OOD data often harms causal faithfulness rather than establishing an upper bound (e.g., on HaluEval, Retrain drops nComp to 0.528 and inflates $|\Delta\mathrm{CE}|$ to 0.2763). Minimizing unconstrained empirical risk distorts the pretrained feature geometry, whereas GAE's geometric constraints anchor the learned dictionary firmly within the true active manifold.
- **Unprecedented Compute Efficiency**: GAE requires only ~2,048 unlabeled activation vectors and runs in 0.5 to 2.9 seconds on a single GPU. It matches or outperforms baseline methods requiring 100M tokens and hours of backpropagation, enabling real-time, on-the-fly explainer adaptation.

## Highlights & Insights
- **Geometric Diagnosis of OOD Interpretability Failure**: Directly identifies the second-moment rotation as the root cause of explanation decay, constructing an end-to-end mathematical link showing that explainer loss is bounded quadratically by the second-moment shift.
- **Closed-Form Procrustes Alignment for Feature Dictionaries**: Formulates subspace alignment as an orthogonal Procrustes problem, deriving a single SVD operation that aligns the high-dimensional dictionary without iterative optimization.
- **Decoupled Asymmetric Ridge Regularization**: The closed-form solution in Step 2 elegantly decouples along the OOD eigenbasis, applying mild shrinkage inside the active subspace and strong shrinkage in the orthogonal complement to eliminate off-subspace artifacts.

## Limitations & Future Work
- **Reliance on Truncated SVD Rank**: GAE uses a predetermined truncation rank $r$, dropping residual $(d-r)$ singular directions that may harbor low-variance or high-frequency features.
- **Frozen Encoder Assumption**: The encoder remains unmodified, assuming that ID-learned features sufficiently span OOD concept space. If distribution shift introduces entirely novel mechanisms absent in ID pretraining, adapting only the decoder cannot activate novel feature directions.
- **Future Directions**: Developing data-driven rank selection strategies, investigating optimal transport on the Grassmann manifold for continuous trajectory interpolation, and extending geometric realignment to multi-layer circuit tracing.

## Related Work & Insights
- **vs. Retraining & Generative Baselines (FaithfulSAE [15], Retrain)**: Retraining requires 100M tokens and hours of gradient computation, risking catastrophic distortion of learned feature geometries. GAE operates in closed form in under 3 seconds using 2K unlabeled tokens, achieving superior causal faithfulness.
- **vs. Residual Boosting (SAEBoost [18])**: SAEBoost stacks a secondary residual dictionary, inflating model footprint and inference compute. GAE maintains the exact parameter dimensions and inference latency of the original explainer.
- **vs. Attribution Robustness [11-14]**: While prior work focuses on input-level perturbations and saliency maps, this work tackles representation-level geometric rotation in mechanistic dictionary learning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the faithfulness gap via second-moment shift and derives an elegant closed-form Procrustes and ridge regression adaptation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated across two model architectures, two dictionary classes, and three distinct distribution shift types with extensive ablations and causal metrics.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical proofs, clear geometric intuition, and impeccable empirical execution.
- Value: ⭐⭐⭐⭐⭐ Solves the compute bottleneck of adapting mechanistic interpretability to dynamic, shifting deployment environments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Optimal Attention Temperature Improves the Robustness of In-Context Learning under Distribution Shift in High Dimensions](../../ICML2026/interpretability/optimal_attention_temperature_improves_the_robustness_of_in-context_learning_und.md)
- [\[ICLR 2026\] Paradigm Shift of GNN Explainer from Label Space to Prototypical Representation Space](../../ICLR2026/interpretability/paradigm_shift_of_gnn_explainer_from_label_space_to_prototypical_representation_.md)
- [\[NeurIPS 2026\] FRInGe: Distribution-Space Integrated Gradients with Fisher–Rao Geometry](https://en.papernotes.org/NeurIPS2026/interpretability/fringe_distribution_space_integrated_gradients_with_fisherrao_geometry/)
- [\[ICLR 2026\] Faithfulness Under the Distribution: A New Look at Attribution Evaluation](../../ICLR2026/interpretability/faithfulness_under_the_distribution_a_new_look_at_attribution_evaluation.md)
- [\[ICLR 2026\] Temporal Superposition and Feature Geometry of RNNs under Memory Demands](../../ICLR2026/interpretability/temporal_superposition_and_feature_geometry_of_rnns_under_memory_demands.md)

</div>

<!-- RELATED:END -->

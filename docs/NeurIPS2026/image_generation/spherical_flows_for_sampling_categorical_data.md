---
title: >-
  [Paper Note] Spherical Flows for Sampling Categorical Data
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][continuous diffusion models] To overcome norm drift and dimension scaling issues in Euclidean continuous flows for discrete sequences, this paper formulates continuous flows on the unit sphere $\mathbb{S}^{d-1}$ via von Mises-Fisher (vMF) conditional paths, reducing the continuity equation to a 1D scalar ODE via radial symmetry and enabling unified ODE, SDE, and predictor-corrector sampling with a single posterior model.
tags:
  - "NeurIPS 2026"
  - "continuous diffusion models"
  - "flow matching"
  - "von Mises-Fisher distribution"
  - "categorical data generation"
  - "predictor-corrector sampling"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/spherical_flows_for_sampling_categorical_data/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/spherical_flows_for_sampling_categorical_data/) for clean math rendering, diagrams, and cross-venue search.

# Spherical Flows for Sampling Categorical Data

**Conference**: NeurIPS 2026  
**arXiv**: [2605.05629](https://arxiv.org/abs/2605.05629)  
**Paper**: [https://arxiv.org/abs/2605.05629](https://arxiv.org/abs/2605.05629) [https://openreview.net/forum?id=uVMZotQcJ7](https://openreview.net/forum?id=uVMZotQcJ7)  
**Code**: [https://github.com/jannis-chemseddine/spherical-flows](https://github.com/jannis-chemseddine/spherical-flows)  
**Area**: Image Generation  
**Keywords**: continuous diffusion models, flow matching, von Mises-Fisher distribution, categorical data generation, predictor-corrector sampling  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/spherical_flows_for_sampling_categorical_data/](https://en.papernotes.org/NeurIPS2026/image_generation/spherical_flows_for_sampling_categorical_data/)  

## TL;DR
To overcome norm drift and dimension scaling issues in Euclidean continuous flows for discrete sequences, this paper formulates continuous flows on the unit sphere $\mathbb{S}^{d-1}$ via von Mises-Fisher (vMF) conditional paths, reducing the continuity equation to a 1D scalar ODE via radial symmetry and enabling unified ODE, SDE, and predictor-corrector sampling with a single posterior model.

## Background & Motivation
Autoregressive models generate one token at a time, while diffusion and flow models can update every position in a single network call. Some methods operate directly on the vocabulary using masking or discrete state transitions. Others map tokens to a continuous space and perturb their embeddings; CDCD, for instance, adds Gaussian noise in Euclidean space.

Even when token embeddings are normalized, the intermediate states of a Euclidean noise path need not lie on the unit sphere. Spherical geodesic interpolation (Slerp) preserves unit norm, but the authors do not use it to construct a closed-form Riemannian score, so they evaluate it with the ODE sampler alone. Can a path keep its states on the sphere and still support both deterministic and stochastic updates?

**Core idea: use a vMF conditional path that depends only on cosine similarity to obtain tangent velocities and scores, then combine them into sequence-level sampling fields with the same per-position token posterior.**

## Method

### Overall Architecture
Each vocabulary token has a learned unit embedding $w_k$, so a length-$L$ sequence is a point on the product sphere $(\mathbb{S}^{d-1})^L$. During training, the **spherical conditional path** perturbs positions independently given the clean sequence, and a Transformer learns the **shared posterior** from the whole noisy sequence. Generation starts with independent uniform spherical noise and uses **spherical sampling** to move toward higher concentration: the sampler can follow the flow ODE alone or insert stochastic corrections between predictor steps. At the end it decodes each token by taking the argmax of the terminal posterior logits.

The diagram shows inference only. The dashed edge marks optional self-conditioning feedback.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    B["Spherical conditional path<br/>supply candidate velocities and scores"]
    A["Independent uniform<br/>spherical noise"] --> C["Shared posterior<br/>read the full sequence state"]
    B --> D["Spherical sampling<br/>weight by posterior and update state"]
    C --> D
    D -->|Continue integration| C
    C -.->|Self-conditioning: previous mean embedding| C
    D -->|Finite terminal concentration| E["Terminal posterior argmax"]
```

### Key Designs

**1. Spherical conditional path: solve for flux along the cosine axis**

The vMF density is proportional to $\exp(\kappa_t\langle w,x\rangle)$ on the sphere: it is uniform at zero concentration and clusters around the clean embedding $w$ as concentration rises, becoming a point mass only in the limit $t\to1$. For $d>1$ and a fixed axis $w$, Theorem 3.2 assumes radial symmetry of both the density and the tangent velocity, together with first-order differentiability in the relevant variables. It does not infer symmetry of arbitrary velocities from density symmetry. Write $s=\langle w,x\rangle$ and take the tangent velocity $\psi_t(s)P_x(w)$, where $P_x(w)=w-sx$. Motion in this direction gives $\dot s=(1-s^2)\psi_t(s)$, so the spherical continuity equation away from the two poles is equivalent to

$$
\partial_t f_t(s)+\partial_s\big[f_t(s)(1-s^2)\psi_t(s)\big]=0,\qquad -1<s<1,
$$

where $f_t$ is proportional to $(1-s^2)^{(d-3)/2}\exp(\kappa_t s)$; the power term comes from the volume element at a given cosine. For the continuously differentiable, strictly increasing vMF schedule from zero to unbounded concentration, Lemma 3.4 and Theorem 3.5 give a unique scalar ODE solution that is continuous and bounded on the closed interval and smooth in its interior. This yields a tangent velocity satisfying the continuity equation. In $\psi_t=\dot\kappa_t\tilde\psi_t$, the factor $\tilde\psi_t$ depends only on concentration, cosine, and dimension and can be precomputed numerically. By contrast, the score follows directly by projecting the gradient of the log density: $\kappa_t P_x(w)$. Proposition 3.7 compares expected cosines: at fixed dimension and small concentration, vMF has leading term $\kappa/d$; at fixed $t$ as $d\to\infty$, Slerp tends to $\sin(\pi t/2)$. This compares signal scales, not high-dimensional generation quality.

**2. Shared posterior: use full-sequence context to weight candidate directions**

Noise is independent across positions given the clean sequence, but the clean tokens themselves are not independent. A candidate velocity or score at position $l$ depends only on its state $x^l$ and candidate $w_k$. Grouping clean sequences that share $w_k$ at position $l$ gives the weight $p_t^l(w_k\mid\mathbf{x})$, the per-position posterior given the entire noisy sequence (§2, §4.1). The network therefore neither enumerates clean sequences nor fits separate velocity and score heads. Both quantities combine the same posterior and tangent projections: the velocity multiplies each term by the candidate-specific $\dot\kappa_t\tilde\psi_t(\langle w_k,x^l\rangle)$, while the score uses the common factor $\kappa_t$.

Optional self-conditioning (SC) summarizes the previous per-position posterior as a mean embedding and adds a linear projection of it to the network input. During training, a gradient-free preview provides this input on $25\%$ of steps, and it is zero otherwise. At inference the previous step's posterior is reused without another network call for the feedback.

**3. Spherical sampling: integrate across concentrations, then correct at a fixed concentration**

The ODE predictor takes Euler steps in concentration coordinates, so $\dot\kappa_t$ cancels under the change of variable. Predictor-corrector (PC) sampling follows a predictor step with Langevin updates at the current concentration, using the score as drift together with spherical Brownian noise. With the exact score, the continuous corrector has the current marginal density as its invariant distribution. That does not mean individual trajectories stay on a level set, or that a learned score and finite step size preserve the density exactly. Retraction restores unit norm after numerical steps; the corrector targets the distribution, not the norm. Appendix B.2 also presents a flow SDE whose update combines velocity, score drift, and noise. In practice, integration stops at finite concentration and the network decodes using embedding inner-product logits plus biases, rather than integrating to infinite concentration.

### Loss & Training
Per-position cross-entropy supervises clean-token prediction from the noisy state (Eq. 27). For fixed vocabulary embeddings, Proposition 4.1 identifies the true per-position posterior as the population optimum in prediction space; it does not guarantee unique joint parameters or accurate fitting by a finite network. The unit embeddings are learned alongside the network, receiving gradients through both conditional noising and the classifier logits. The theoretical objective samples time uniformly, while training uses the same adaptive scheme across paths: it samples from a fitted monotone cross-entropy curve, concentrating draws where the loss changes faster.

## Key Experimental Results

### Main Results

NFE counts network evaluations, not measured latency. The continuous models share a DiT-style backbone. At fixed NFE, the PC sweep varies the predictor–corrector allocation ($\mathrm{NFE}=n(1+k)$), time grid, and corrector step size, among other settings. Entries are selected configurations, not sweep averages (§5, Appendix D.1). For text, GPT-2-large scores 1,024 unconditional samples; the paper reports generative perplexity (PPL, lower is better) and mean per-sample entropy $H$. Parentheses show achieved entropy, not the selection threshold.

| Task (paper table) | NFE | Setting and metric | vMF | Euclidean VP | Reference |
|---|---:|---|---:|---:|---|
| Sudoku-Extreme (Table 1) | 128 | PC, validity ↑ | 74.5% | 69.1% | MDM $p=0.5$ with remasking: 56.7% |
| LM1B (Table 3) | 128 | PC + SC, PPL ↓, $H\ge4.34$ | 77.5 (4.34) | 88.9 (4.34) | AR: 66.7, entropy not reported |
| LM1B (Table 3) | 128 | PC + SC, PPL ↓, $H\ge4.15$ | 27.0 (4.17) | 83.1 (4.33) | DFM Diagonal: 75.82 (4.19) |
| GSM8K, trained on TinyGSM (Table 4) | 1024 | PC + SC, accuracy ↑ | 43.5% | 28.5% | MDLM and spherical FLM both 18.0%; AR sampling 53.9%, greedy 63.3% |
| OpenWebText (Table 5) | 1024 | ODE + SC, PPL ↓ | 36.0 (5.20) | 36.3 (5.22) | LangFlow: 36.5 (5.25); AR: 35.9, entropy not reported |
| OpenWebText (Table 21) | 1024 | PC + SC (including delayed onset), PPL ↓, $H\ge5.44$ | 55.5 (5.44) | 59.3 (5.44) | The floor is the data entropy |

Sudoku clue cells are pinned, and validity is the fraction of 1,000 held-out puzzles for which the generated board satisfies all constraints. A separate confidence-based discrete sampler with adaptive stopping and no retraining reaches 75.5% at a measured 64 NFE (Table 15), so the Table 1 lead does not extend to every discrete sampler. GSM8K uses all 1,319 test problems, generating one Python solution per problem and scoring its executed answer. The AR references on this task use 512 sequential decoding passes; NFE alone cannot establish which method has lower latency.

### Ablation Study

The table separates the path, sampler, and SC. The Sudoku figures are for time-conditioned models; Table 1 does not give a corresponding SC ablation. GSM8K results are from Table 4. All values are percentages; dashes are unreported settings, not zeros.

| Path | Sudoku ODE / PC (NFE=128) | GSM8K without SC: ODE / PC (NFE=1024) | GSM8K with SC: ODE / PC (NFE=1024) |
|---|---:|---:|---:|
| vMF | 65.8% / 74.5% | 6.4% / 33.0% | 23.7% / 43.5% |
| Slerp | 49.4% / — | 5.0% / — | 14.9% / — |
| VP | 53.4% / 69.1% | 7.7% / 12.7% | 18.3% / 28.5% |
| VE | 48.0% / 46.5% | 2.1% / 1.9% | 3.5% / 4.1% |

### Key Findings
- On Sudoku, switching to PC adds 8.7 percentage points for vMF and 15.7 for VP; vMF still leads by 5.4 points under PC. On GSM8K with SC, PC raises vMF from 23.7% to 43.5% (19.8 points), 15.0 points above VP in the same setting. The vMF PC result with SC is 10.5 points higher than without it. These are comparisons of tuned configurations, not proof that preserving unit norm caused the gain. In Appendix Table 27, vMF + SC reaches 43.1% with the SDE at 512 NFE, a different budget from Table 4.
- On LM1B, the 27.0 result comes from a relaxed entropy floor and is not directly comparable to results at data entropy. At the same $H=4.34$, vMF still leads VP (77.5 vs. 88.9). Under ODE sampling without SC, VP instead has lower PPL than vMF (140.4 vs. 171.8, Table 2).
- On OpenWebText, 36.0 is an ODE result below data entropy. At 1024 NFE with the ODE, delaying SC restores vMF entropy to 5.46 but raises PPL to 73.9 (Table 5). With PC at data entropy, vMF leads VP; at the relaxed $H\ge5.35$ floor, VP has lower PPL (36.2 vs. 38.9, Table 21).

## Highlights & Insights
- **One-dimensional flux cuts the cost of computing velocity**: The vocabulary may be large, but the scalar part of the conditional velocity depends on concentration, cosine similarity, and dimension rather than token identity. The same numerical table serves all candidates.
- **One posterior, two uses**: Deterministic velocity and the score for stochastic sampling use the same network output. This lets the authors compare samplers on a fixed checkpoint rather than mixing training and sampling differences.

## Limitations & Future Work
- **Numerics at high concentration and dimension**: The conditional velocity and the cosine distribution's cumulative distribution function still need numerical evaluation. Appendix C.3 uses a flux formulation and log shifting to mitigate density underflow.
- **Results depend on budget and metrics**: The best PC configuration on GSM8K still trails both AR references, and text PPL must be read alongside entropy. Appendix E reports variability across five inference seeds, not across independent training runs.

## Related Work & Insights
- **vs. CDCD / LangFlow (continuous Euclidean methods)**: Euclidean noise paths do not require intermediate states to have unit norm; vMF confines states to the sphere and provides a closed-form conditional score.
- **vs. Slerp (spherical geodesic interpolation)**: Both preserve unit norm; the paper evaluates Slerp only with an ODE. The paths differ in how their expected cosine varies with dimension, a separate issue from constructing a corrector.
- **vs. MDLM / SEDD (discrete diffusion)**: Discrete diffusion defines transitions directly on symbols; spherical flows evolve continuous embeddings before decoding symbols.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Uses radial symmetry to obtain the spherical vMF conditional velocity and gives a closed-form conditional score.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarks spanning discrete puzzles, language modeling, and mathematical reasoning across ODE, PC, and appendix flow SDE comparisons.
- Writing Quality: ⭐⭐⭐⭐⭐ Mathematically rigorous, geometrically intuitive, and clearly presented.
- Value: ⭐⭐⭐⭐⭐ Establishes a principled geometric paradigm for continuous generative modeling of categorical data.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] ReSFlow: Rectifying Categorical Flows on Statistical Manifolds for One-Step Generation](https://en.papernotes.org/NeurIPS2026/generative_models/resflow_rectifying_categorical_flows_on_statistical_manifolds_for_one_s/)
- [\[NeurIPS 2026\] Wasserstein Residuals: Learning Gradient Flows from Population Dynamics](https://en.papernotes.org/NeurIPS2026/learning_theory/wasserstein_residuals_learning_gradient_flows_from_population_dynamics/)
- [\[NeurIPS 2026\] Spin-Weighted Spherical Harmonics Enable Complete and Scalable E(3)-Equivariant Networks](https://en.papernotes.org/NeurIPS2026/physics/spin-weighted_spherical_harmonics_enable_complete_and_scalable_e3-equivariant_ne/)
- [\[AAAI 2026\] Break the Tie: Learning Cluster-Customized Category Relationships for Categorical Data Clustering](../../AAAI2026/others/break_the_tie_learning_cluster-customized_category_relationships_for_categorical.md)
- [\[NeurIPS 2026\] Neural Galerkin Normalizing Flows for Bayesian Inference of Diffusions with Inaccessible Boundaries](https://en.papernotes.org/NeurIPS2026/others/neural_galerkin_normalizing_flows_for_bayesian_inference_of_diffusions_with_inac/)

</div>

<!-- RELATED:END -->

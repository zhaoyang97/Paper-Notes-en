---
title: >-
  [Paper Note] Embedding Foundation Model Predictions in Discrete-Choice Models with Structural Guarantees
description: >-
  [NeurIPS 2026][Learning Theory][Tabular Foundation Models] To fix behavioral validity failures in tabular foundation models applied to discrete choice (such as cost-monotonicity violations and negative values of time), this paper proposes a two-stage adapter that embeds frozen foundation model predictions into a multinomial logit utility, mathematically guaranteeing the preservation of the structural marginal rate of substitution while recovering most of the accuracy advantag…
tags:
  - "NeurIPS 2026"
  - "Learning Theory"
  - "Tabular Foundation Models"
  - "Discrete-Choice Models"
  - "Structural Guarantees"
  - "Marginal Rate of Substitution"
  - "Economic Consistency"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/embedding_foundation_model_predictions_in_discrete_choice_models_with_structural/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/embedding_foundation_model_predictions_in_discrete_choice_models_with_structural/) for clean math rendering, diagrams, and cross-venue search.

# Embedding Foundation Model Predictions in Discrete-Choice Models with Structural Guarantees

**Conference**: NeurIPS 2026  
**arXiv**: [2606.26432](https://arxiv.org/abs/2606.26432)  
**Area**: Learning Theory  
**Keywords**: Tabular Foundation Models, Discrete-Choice Models, Structural Guarantees, Marginal Rate of Substitution, Economic Consistency  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/embedding_foundation_model_predictions_in_discrete_choice_models_with_structural/](https://en.papernotes.org/NeurIPS2026/learning_theory/embedding_foundation_model_predictions_in_discrete_choice_models_with_structural/)  

## TL;DR
To fix behavioral validity failures in tabular foundation models applied to discrete choice (such as cost-monotonicity violations and negative values of time), this paper proposes a two-stage adapter that embeds frozen foundation model predictions into a multinomial logit utility, mathematically guaranteeing the preservation of the structural marginal rate of substitution while recovering most of the accuracy advantage.

## Background & Motivation
Discrete-choice modeling serves as an indispensable methodological foundation across transportation economics, public policy design, and market demand forecasting. For instance, commuter mode-choice forecasts establish the empirical value of time (VOT), directly anchoring multi-billion-dollar cost-benefit evaluations for high-speed rail, transit, and highway infrastructure projects; similarly, willingness-to-pay (WTP) measurements derived from discrete-choice experiments guide product pricing strategies and consumer privacy labeling policies. These high-stakes policy domains impose two simultaneous demands on predictive models: they must accurately forecast which alternative an agent chooses, and they must reliably predict how choice distributions respond to structural counterfactual interventions, such as changes in travel costs, transit times, or fee structures.

Standard multinomial logit (MNL) models satisfy economic consistency by construction: sign-constrained cost coefficients enforce strictly monotone decreasing demand, analytically tractable coefficient ratios yield closed-form trade-off metrics (such as the value of time $\beta_{\text{time}} / \beta_{\text{cost}}$), and unavailable alternatives are mechanically assigned zero probability. However, their restrictive linear-in-parameters utility formulation caps predictive accuracy. Modern tabular foundation models, including TabPFN and Mitra, invert this trade-off by driving classification accuracy to state-of-the-art levels through in-context learning. Yet their raw predictions frequently collapse under behavioral scrutiny: raising prices can spuriously increase predicted choice probabilities (violating cost monotonicity on up to 71% of test instances), implied values of time flip to negative or astronomically distorted values, and nonzero probabilities leak onto choices excluded from an individual's consideration set. Existing remedies all exhibit prohibitive trade-offs: architecturally constrained monotonic neural networks eradicate monotonicity violations but abandon closed-form trade-off ratios; knowledge distillation into an MNL student remains bottlenecked by the student's limited linear capacity; and penalized fine-tuning requires gradient access incompatible with in-context inference.

To bridge this fundamental divide between predictive accuracy and structural validity, this paper adopts an architectural decoupling strategy: rather than altering the internal representations of the foundation model or discarding structural utility specifications, the foundation model's multi-class prediction probabilities are treated as precomputed, gradient-free features embedded directly into a structurally constrained multinomial logit framework. **Core idea: propose a two-stage behavioral adapter that fits sign-constrained structural parameters via maximum likelihood in Stage 1 and subsequently freezes them to optimize a lightweight neural correction network on foundation model predictions in Stage 2, formally proving that two-stage estimation guarantees exact marginal-rate-of-substitution preservation while joint optimization induces parameter non-identifiability.**

## Method

### Overall Architecture
The proposed method introduces a two-stage behavioral adapter tailored for discrete-choice prediction under formal economic guarantees. In a discrete-choice setting with $N$ observations, each sample provides a feature vector $\mathbf{x}_i \in \mathcal{X}$, a choice set of available alternatives $\mathcal{K}_i \subseteq \{1, \dots, K\}$, and an observed choice $y_i \in \mathcal{K}_i$. The adapter structures the latent utility of each alternative $k$ as an additive combination of an economically interpretable structural utility $V_k^{\text{struct}}$ and a foundation model correction term $g_k(\mathbf{q}(\mathbf{x}_i))$.

During model execution, the tabular foundation model runs a single, gradient-free forward pass on the raw input attributes to generate an offline predicted choice probability vector $\mathbf{q}(\mathbf{x}_i) \in \Delta^{K-1}$. A small multi-layer perceptron $g$ maps this probability simplex into utility corrections for each alternative. Throughout counterfactual auditing and inference, the framework enforces a strict "fixed-$\mathbf{q}$" intervention protocol, ensuring that attribute perturbations enter exclusively through structural utility channels without triggering uncontrolled black-box drift.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input Attributes & Availability<br/>x_i, K_i"] --> FM["Foundation Model Forward Pass<br/>offline predicted probabilities q(x_i)"]
    In --> S1["Stage 1: Constrained MNL Fitting<br/>structural parameters β* (g ≡ 0)"]
    FM --> S2["Stage 2: Frozen Parameter Correction<br/>train small MLP g(q) on frozen β*"]
    S1 --> Comb["Additive Utility Combination<br/>V_k = β*^T φ_k + g_k(q)"]
    S2 --> Comb
    Comb --> Mask["Availability Mask & Softmax<br/>P_k = exp(V_k) / ∑_{j∈K_i} exp(V_j)"]
    Mask --> Out["Predictions & Behavioral Audit<br/>100% monotonicity & analytical VOT"]
```

### Key Designs

**1. Utility Decoupling and the Fixed-q Intervention Protocol: Insulating Counterfactuals from Black-Box Gradients**

Foundation models evaluated directly under counterfactual interventions frequently exhibit erratic local sensitivities, destroying monotonic demand curves and distorting marginal rates of substitution. To prevent these failures, the adapter defines the utility for alternative $k$ as a linear-plus-neural composite:
$$V_k(\mathbf{x}_i) = \boldsymbol{\beta}^{\top} \boldsymbol{\phi}_k(\mathbf{x}_i) + g_k(\mathbf{q}(\mathbf{x}_i))$$
where $\boldsymbol{\phi}_k(\mathbf{x}_i)$ denotes alternative-specific attribute transformations (capturing travel time, cost, alternative-specific constants, and sociodemographic interactions), structural cost coefficients are reparameterized as $\beta = -\exp(\theta)$ to guarantee negative signs, and $g: \Delta^{K-1} \to \mathbb{R}^K$ is a two-hidden-layer MLP of width 32. Under the audit's fixed-$\mathbf{q}$ protocol, whenever an attribute or cost coordinate $x_{ij}$ is perturbed, the foundation model's probability vector $\mathbf{q}_i$ is held strictly invariant at its unperturbed baseline value ($\partial \mathbf{q}_i / \partial x_{ij} = 0$). As a result, counterfactual responses are channeled entirely through the structurally constrained utility function, preventing spurious derivative contributions from out-of-distribution inputs.

**2. Exact Preservation of Marginal Rates of Substitution: Guaranteeing Analytical Values of Time**

For discrete-choice models to be deployed in economic and transportation planning, marginal rates of substitution such as the value of travel time savings must possess mathematical stability. The authors establish Proposition 1: under the fixed-$\mathbf{q}$ protocol, for any two attributes $j$ and $j'$ that enter alternative $k$'s utility exclusively through $V_k^{\text{struct}}$, the model's marginal rate of substitution is identical to the ratio of the Stage 1 structural coefficients:
$$\mathrm{MRS}_{j,j'}(\mathbf{x}_i) \equiv \frac{\partial V_k(\mathbf{x}_i) / \partial x_{ij}}{\partial V_k(\mathbf{x}_i) / \partial x_{ij'}} = \frac{\beta^*_j}{\beta^*_{j'}}$$
Furthermore, because the multinomial logit derivative factor $P_k(1-P_k)$ cancels exactly in the ratio of probability derivatives for alternative-specific attributes, the empirical value-of-time audit estimator $\rho^{\mathrm{VOT}}_{\text{time,cost}} = (\partial P_k / \partial x_{\text{time}}) / (\partial P_k / \partial x_{\text{cost}})$ simplifies analytically to $\beta^*_{\text{time}} / \beta^*_{\text{cost}}$. Consequently, the resulting value-of-time estimates are completely invariant to the choice or architecture of the foundation model and the specific weights in $g$.

**3. Structural Identifiability Breakdown Under Joint Optimization: The Theoretical Case for Two-Stage Fitting**

A natural architectural baseline would train $\boldsymbol{\beta}$ and $g$ jointly end-to-end; however, Proposition 2 proves that joint optimization introduces structural non-identifiability. Whenever the foundation model's probability vector $\mathbf{q}(\mathbf{x})$ continuously recovers the cost attribute ($\mathrm{cost}_k(\mathbf{x}) = \kappa_k(\mathbf{q}(\mathbf{x}))$) and the correction family $\mathcal{G}$ possesses universal approximation capacity on continuous functions, any joint minimizer $(\boldsymbol{\beta}^{(0)}, g^{(0)})$ admits a one-parameter family of equivalent solutions:
$$\{(\boldsymbol{\beta}^{(c)}, g^{(c)}): \beta^{(c)}_{\text{cost}} = \beta^{(0)}_{\text{cost}} + c, \quad g^{(c)}_k(\mathbf{q}) = g^{(0)}_k(\mathbf{q}) - c \cdot \kappa_k(\mathbf{q})\}$$
Because subtracting $c \cdot \kappa_k(\mathbf{q})$ from $g_k$ precisely offsets shifting $\beta_{\text{cost}}$ by $+c$, the predicted choice probabilities and negative log-likelihood remain perfectly invariant. Gradient descent on the joint objective will thus select an arbitrary, initialization-dependent parameter configuration rather than the true maximum likelihood estimate. The two-stage protocol eliminates this degenerate solution manifold by freezing $g \equiv 0$ in Stage 1 to obtain unique, identifiable structural estimates $\boldsymbol{\beta}^*$, and then fixing $\boldsymbol{\beta}^*$ in Stage 2 to train $g$ via zero-initialized output weights.

### Loss & Training
The framework optimizes the empirical cross-entropy negative log-likelihood across sequential stages:
$$L(\boldsymbol{\beta}, g) = -\frac{1}{N} \sum_{i=1}^N \log P_{y_i}(\mathbf{x}_i; \boldsymbol{\beta}, g)$$
In Stage 1, setting $g \equiv 0$ recovers the constrained maximum likelihood estimate $\boldsymbol{\beta}^* = \arg\min_{\boldsymbol{\beta}} L(\boldsymbol{\beta}, 0)$. In Stage 2, $\boldsymbol{\beta}^*$ is frozen, and gradient optimization updates only the parameters of $g$, with hidden layers initialized via He normal initialization and output layer weights initialized to zero. To guard against label memorization, a $k=5$ stratified cross-fitting protocol is deployed for training rows across all cells (with the sole exception of TabPFN-LPMC due to CUDA attention kernel context limitations), while test predictions $\mathbf{q}_i$ are strictly out-of-context.

## Key Experimental Results

### Main Results
The empirical evaluation spans three benchmark discrete-choice datasets: **Swissmetro** (10,719 stated-preference commuter choices across train, car, and Swissmetro), **LPMC** (81,086 revealed-preference London passenger travel trips), and **IoT-Wearables** (6,362 stated-preference device choices across 728 clustered subjects). Models compared include the standard Multinomial Logit (MNL), raw foundation models (**Mitra** and **TabPFN**), an architecturally constrained Monotonic Neural Network (Monotonic NN), a feature-augmented logit (feat-aug), and the proposed two-stage Adapter.

The table below reports test accuracy, cost monotonicity compliance rate, marginal trade-off ratios (VOT in CHF/hr for Swissmetro, GBP/hr for LPMC public transit/drive; WTP in USD for IoT-Wearables function/label attributes), and post-calibration Expected Calibration Error (ECE):

| Dataset | Model | Test Accuracy (%) [Mitra / TabPFN] | Cost Monotonicity (%) [Mitra / TabPFN] | Trade-off Ratio [Mitra / TabPFN] | ECE (%) [Mitra / TabPFN] |
|:---|:---|:---:|:---:|:---:|:---:|
| **Swissmetro** | MNL | 63.6 / 63.6 | 100 / 100 | 84.4 / 84.4 | 4.0 / 4.0 |
| | raw FM | 77.7 / 78.0 | — / **96.4** | — / **72.5** | — / 15.7 |
| | Monotonic NN | 63.1 / 63.1 | 100 / 100 | — / — | — / — |
| | feat-aug | 77.4 / 77.4 | 100 / 100 | **1509 / 678** | 9.6 / 16.8 |
| | **Adapter (Ours)** | **76.3 / 76.4** | **100 / 100** | **84.4 / 84.4** | **8.4 / 17.0** |
| **LPMC** | MNL | 69.9 / 69.9 | 100 / 100 | 1.8 / 16.6 | 2.2 / 2.2 |
| | raw FM | 74.2 / 74.4 | — / **28.9** | — / **4.1 / -14.5** | — / 0.9 |
| | Monotonic NN | 52.6 / 52.6 | 100 / 100 | — / — | — / — |
| | feat-aug | 74.0 / 74.3 | 100 / 100 | 10.3 / 6.7 (Mitra) | 0.7 / 0.7 |
| | **Adapter (Ours)** | **72.8 / 72.9** | **100 / 100** | **1.8 / 16.6** | **1.3 / 1.3** |
| **IoT-Wearables** | MNL | 62.5 / 62.5 | 100 / 100 | 26.1 / 10.0 | 3.4 / 3.4 |
| | raw FM | 67.1 / 67.0 | **45.6 / 40.8** | **0.0 / -0.1 (Mitra)** | 4.2 / 4.3 |
| | Monotonic NN | 64.1 / 64.1 | 100 / 100 | — / — | — / — |
| | feat-aug | 67.3 / 67.4 | 100 / 100 | 14.9 / 5.4 (Mitra) | 3.2 / 4.1 |
| | **Adapter (Ours)** | **65.7 / 66.5** | **100 / 100** | **26.1 / 10.0** | **2.7 / 3.6** |

*Note: Bold highlights severe structural failures, such as monotonicity breakdown below 100%, negative trade-off ratios, or astronomical drift in feature-augmented models. Availability leakage on Swissmetro is strictly $<10^{-9}$ for MNL and Adapter, whereas raw TabPFN leaks $5 \times 10^{-4}$ and raw Mitra leaks $2 \times 10^{-3}$ onto formally unavailable modes.*

### Ablation Study
The table below summarizes test accuracy across five ablation variants over 10 bootstrap replicates (mean $\pm$ standard deviation):

| Config | Key Mechanism & Specification | Swissmetro [Mitra / TabPFN] | LPMC [Mitra / TabPFN] | IoT-Wearables [Mitra / TabPFN] |
|:---|:---|:---:|:---:|:---:|
| **A1: Log-probability only** | $V_k = V_k^{\text{struct}} + \alpha \log q_k$ without MLP | 76.42±0.10 / 77.10±0.05 | 71.89±0.06 / 72.06±0.04 | 63.25±1.01 / 63.42±0.93 |
| **A2: Adapter (Primary)** | $V_k = V_k^{\text{struct}} + g_k(\mathbf{q})$ via two-stage training | **76.44±0.25 / 76.67±0.27** | **72.94±0.10 / 72.86±0.11** | **66.43±0.61 / 66.34±0.54** |
| **A3: Joint training** | Joint backpropagation into $\boldsymbol{\beta}$ and $g$ | 76.97±0.23 / 77.00±0.27 | 73.99±0.07 / 74.19±0.09 | 66.66±0.54 / 66.61±0.49 |
| **A5: Capacity sweep** | Width (16, 32, 64) and depth (1, 2 layers) | 76.45–76.49 / 76.67–76.73 | 72.89–72.90 / 72.78–72.88 | 65.63–66.65 / 66.16–66.47 |

*Counterfactual aggregate share response (+10% cost perturbation): in 16 market scenarios, raw foundation models predict positive demand shifts in 6 scenarios (e.g., TabPFN predicts +3.24 pp demand surge on IoT-alt1). By contrast, both the Adapter and MNL predict negative demand shifts across 100% of scenarios.*

### Key Findings
- **High Structural Validity at Minimal Accuracy Cost**: The two-stage adapter trails the raw unconstrained foundation model by at most 2.0 percentage points across all benchmarks, while boosting accuracy over the baseline MNL by 6.4 pp on average (up to 12.8 pp). The gain is positive in 10/10 bootstrap replicates on every cell ($p \approx 0.002$ binomial sign test, McNemar paired $p < 10^{-10}$).
- **Joint Training Collapses Cost Coefficients**: While joint training (A3) achieves marginally higher accuracy (+0.5 pp), its structural cost coefficients shrink by a factor of $3\times$ to $17\times$ on transportation benchmarks as $g(\mathbf{q})$ absorbs cost variation, empirically confirming Proposition 2.
- **Graceful Context Degradation**: Under context restriction (A4 on Swissmetro with context reduced to 50%, 25%, and 10%), the adapter degrades gracefully and retains at least 6.0 pp of accuracy gain over MNL even at 10% context size.

## Highlights & Insights
- **Probabilistic Embedding Paradigm**: Rather than wrestling with latent-space manifold constraints, the framework treats black-box foundation model output probabilities as a frozen input feature, making the architecture entirely model-agnostic.
- **Fixed Protocol as a Proof Anchor**: By freezing the foundation model vector $\mathbf{q}$ during counterfactual audits, the chain-rule term $\nabla_{\mathbf{q}} g^{\top} (\partial \mathbf{q} / \partial x)$ vanishes identically, transforming economic trade-off consistency into a mathematical theorem.
- **Identifiability Pitfall Characterization**: Through functional analysis, the paper rigorously identifies why end-to-end joint training fails in econometric settings, explaining the empirical parameter absorption observed in prior hybrid literature.

## Limitations & Future Work
- **Dependence on Stage 1 Specification**: Because the adapter preserves structural MRS exactly, it inherently inherits any specification errors present in the Stage 1 multinomial logit formulation.
- **Elevated Calibration Error on Specific Benchmarks**: On Swissmetro, the adapter's post-calibration ECE remains elevated (8.4% for Mitra, 17.0% for TabPFN) due to systematic bias-driven miscalibration that post-hoc scaling methods fail to eliminate.
- **Discrete Attribute Sensitivity Limits**: Standard finite-difference derivative audits at 1% perturbation scales suffer from float32 numerical rounding on discrete binary indicators, necessitating discrete-flip protocols.

## Related Work & Insights
- **vs TasteNet (Han et al., 2022)**: TasteNet estimates individual-specific taste coefficients via neural networks to capture taste heterogeneity; in contrast, this work integrates frozen pre-trained foundation models while preserving macro-level structural economic guarantees.
- **vs Constrained Monotonic Neural Networks (Sartor et al., 2025; Sill, 1997)**: Monotonic networks enforce positive weights to guarantee monotonicity, but they lack closed-form trade-off ratios and suffer significant accuracy degradation (falling to 52.6% on LPMC); the adapter achieves near-SOTA accuracy with exact analytical ratios.
- **vs Knowledge Distillation (Hinton et al., 2015)**: Distilling foundation models into an MNL student restricts capacity to linear utility limits; the adapter's additive neural correction overcomes this expressive ceiling.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering framework addressing economic validity failures in tabular foundation models for discrete-choice tasks.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across three distinct datasets, two foundation models, five ablation suites, and counterfactual aggregate-share evaluations.
- Writing Quality: ⭐⭐⭐⭐⭐ Mathematically rigorous, with transparent propositions, clean proofs, and exceptional empirical clarity.
- Value: ⭐⭐⭐⭐⭐ Substantial methodological value for the deployment of machine learning and foundation models in econometrics, transit planning, and policy analysis.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Tree Search With Predictions](https://en.papernotes.org/NeurIPS2026/learning_theory/tree_search_with_predictions/)
- [\[ICLR 2026\] Information Estimation with Discrete Diffusion](../../ICLR2026/learning_theory/information_estimation_with_discrete_diffusion.md)
- [\[NeurIPS 2026\] Even More Guarantees for Variational Inference in the Presence of Symmetries](https://en.papernotes.org/NeurIPS2026/learning_theory/even_more_guarantees_for_variational_inference_in_the_presence_of_symmetries/)
- [\[ICLR 2026\] Characterizing the Discrete Geometry of ReLU Networks](../../ICLR2026/learning_theory/characterizing_the_discrete_geometry_of_relu_networks.md)
- [\[NeurIPS 2026\] Continuity Laws for Sequential Models](https://en.papernotes.org/NeurIPS2026/learning_theory/continuity_laws_for_sequential_models/)

</div>

<!-- RELATED:END -->

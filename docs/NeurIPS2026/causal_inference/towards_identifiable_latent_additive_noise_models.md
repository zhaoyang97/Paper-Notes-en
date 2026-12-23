---
title: >-
  [Paper Note] Towards Identifiable Latent Additive Noise Models
description: >-
  [NeurIPS 2026][Causal Inference][causal representation learning] This paper overcomes the restrictive functional assumptions of existing causal representation learning by showing that environment-induced changes in causal influences guarantee component-wise identifiability for latent additive noise and post-nonlinear models, accompanied by an ELBO-based variational inference algorithm evaluated on synthetic, fMRI, and human motion capture data.
tags:
  - "NeurIPS 2026"
  - "Causal Inference"
  - "causal representation learning"
  - "identifiability"
  - "additive noise models"
  - "nonlinear ICA"
  - "post-nonlinear models"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/causal_inference/towards_identifiable_latent_additive_noise_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/causal_inference/towards_identifiable_latent_additive_noise_models/) for clean math rendering, diagrams, and cross-venue search.

# Towards Identifiable Latent Additive Noise Models

**Conference**: NeurIPS 2026  
**arXiv**: [2403.15711](https://arxiv.org/abs/2403.15711)  
**Paper**: [arXiv PDF](https://arxiv.org/pdf/2403.15711)  
**Area**: Causal Inference  
**Keywords**: causal representation learning, identifiability, additive noise models, nonlinear ICA, post-nonlinear models  
**Web**: [https://en.papernotes.org/NeurIPS2026/causal_inference/towards_identifiable_latent_additive_noise_models/](https://en.papernotes.org/NeurIPS2026/causal_inference/towards_identifiable_latent_additive_noise_models/)  

## TL;DR
This paper overcomes the restrictive functional assumptions of existing causal representation learning by showing that environment-induced changes in causal influences guarantee component-wise identifiability for latent additive noise and post-nonlinear models, accompanied by an ELBO-based variational inference algorithm evaluated on synthetic, fMRI, and human motion capture data.

## Background & Motivation
Causal representation learning (CRL) aims to reconstruct latent causal variables and their directed acyclic graph (DAG) structure from high-dimensional, unstructured observations. Uncovering these generative mechanisms is central to robust generalization under distribution shifts, out-of-distribution planning, and domain adaptation. However, establishing identifiability—the guarantee that the learned latent factors uniquely recover the ground-truth variables up to trivial ambiguities—has historically demanded severe functional constraints, such as restricting latent causal mechanisms to linear Gaussian setups, linear additive noise models, or specific polynomials. These rigid assumptions substantially impair representation capacity and real-world applicability.

Recent breakthroughs leverage distribution shifts or contextual changes across environments to break rotational symmetry and enable identifiability. Nevertheless, existing methods face a persistent gap between theory and practical deployment: many require knowing the intervention targets beforehand (such as single-node interventions) or depend on paired interventional data that is infeasible to acquire in observational settings. More critically, when relying on nonlinear ICA solely to identify exogenous noise components, any environment-invariant component within the causal mechanisms can be absorbed into the nonlinear observation mapping, rendering the true latent causal coordinates unidentifiable.

This work bridges this gap by explicitly decomposing latent causal mechanisms into exogenous noise shifts and environment-modulated causal functions, formalizing a non-parametric vanishing-derivative condition to eliminate invariant confounding links across environments. **Core idea: by leveraging environment-modulated causal mechanisms that locally vanish in at least one environment, the framework establishes component-wise identifiability for latent additive noise and post-nonlinear models without prior knowledge of intervention targets, extending to partial identifiability when only a subset of mechanisms changes.**

## Method

### Overall Architecture
The data generation process posits that high-dimensional observations $\mathbf{x} = \mathbf{f}(\mathbf{z})$ are produced by an invertible smooth mapping $\mathbf{f}$ from latent causal variables $\mathbf{z} \in \mathbb{R}^\ell$. These latent variables follow an additive noise model modulated by an environmental or contextual surrogate variable $\mathbf{u}$: $z_i = g_i^{\mathbf{u}}(\mathrm{pa}_i) + n_i$ (or post-nonlinear distortion $\bar{z}_i = \bar{g}_i(z_i)$), where exogenous noise terms $\mathbf{n}$ originate from a two-parameter exponential family conditioned on $\mathbf{u}$. The overall inference framework operates as a topological autoregressive variational autoencoder: an encoder infers posterior distributions $q(\mathbf{z}|\mathbf{x}, \mathbf{u})$, a decoder reconstructs $\mathbf{x}$, and an autoregressive prior network incorporates learned sparse mask vectors $\mathbf{m}_i(\mathbf{u})$ to simultaneously discover the latent DAG and capture environmental mechanism shifts.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Environment Context u and High-Dimensional Observations x"] --> B["Environment-Modulated Latent Additive Noise Mechanism<br/>Exponential family noise + topological causal mapping"]
    B --> C["Vanishing Causal Influence Identifiability Condition<br/>Vanishing gradient eliminates invariant components"]
    C --> D["Extension to Latent Post-Nonlinear Models<br/>Component-wise invertible nonlinear mappings"]
    D --> E["Autoregressive Variational Inference Architecture<br/>ELBO objective + L1 structural sparsity regularization"]
```

### Key Designs

**1. Environment-modulated latent additive noise models and the nonlinear ICA bridge: recovering exogenous noise via exponential family statistics**
To identify latent causal factors without requiring known intervention targets, the generative model characterizes exogenous noise $\mathbf{n}$ via a two-parameter exponential family conditioned on context $\mathbf{u}$: $p_{(\mathbf{T}, \boldsymbol{\eta})}(\mathbf{n}|\mathbf{u}) = \prod_i \frac{\exp(\sum_j T_{i,j}(n_i)\eta_{i,j}(\mathbf{u}))}{Z_i(\mathbf{u})}$, coupled with structural equations $z_i = g_i^{\mathbf{u}}(\mathrm{pa}_i) + n_i$. Because the transformation $\mathbf{h}^{\mathbf{u}}: \mathbf{n} \mapsto \mathbf{z}$ across the topological causal ordering possesses a lower-triangular Jacobian with unit diagonal, its Jacobian determinant identically equals 1 ($|\det \mathbf{J}_{\mathbf{h}^{\mathbf{u}}}| = 1$). This volume-preserving property preserves marginal density equivalence and ensures that matching observational likelihoods yields an exact linear system on sufficient statistics across $2\ell + 1$ diverse environments, proving that true noise variables $\mathbf{n}$ and recovered noise $\hat{\mathbf{n}}$ are related up to a permutation and scaling matrix $\mathbf{P}$.

**2. Non-parametric vanishing condition for causal influence: ruling out invariant components to achieve component-wise identifiability**
Merely identifying independent noise terms $\mathbf{n}$ does not guarantee component-wise recovery of the causal variables $\mathbf{z}$. If the causal influence of parents $\mathrm{pa}_i$ on $z_i$ contains an environment-invariant component, that component can be absorbed into the observational mapping $\mathbf{f}$, inducing alternative observationally equivalent coordinates. To eliminate this ambiguity, the authors introduce Assumption (iii): for each latent causal variable $z_i$, there exists an environment $\mathbf{u}_i$ in which the partial derivative of $g_i^{\mathbf{u}}$ with respect to each parent node vanishes:
$$\frac{\partial g_i^{\mathbf{u}=\mathbf{u}_i}(\mathrm{pa}_i)}{\partial z_j} = 0, \quad \forall z_j \in \mathrm{pa}_i$$
In environment $\mathbf{u}_i$, node $z_i$ reduces purely to its exogenous noise $n_i$. By combining this property with the lower-triangular structure of the transformation Jacobian $\mathbf{J}_{\mathbf{\Phi}}$, all off-diagonal entries are proven to vanish ($J_{\mathbf{\Phi}_{i,j}} = 0$ for $i > j$), reducing the relation between ground-truth and learned causal variables to component-wise affine equivalence: $\mathbf{z} = \mathbf{P}\hat{\mathbf{z}} + \mathbf{c}$.

**3. Partial identifiability guarantees and extension to post-nonlinear formulations: expanding applicability under weak shifts and general distortions**
In empirical settings, complete inhibition of causal mechanisms may only hold for a subset of variables. Theorem 3.6 demonstrates that identifiability holds locally: any node meeting the vanishing-derivative condition (or any root node lacking parents) is identifiable up to scaling and shift ($\mathbf{z}_i = s_j \hat{z}_j + c_j$), and unidentifiability in parent nodes does not propagate downstream to contaminate identifiable children. Furthermore, recognizing the functional limits of purely additive noise, the authors extend this result to latent post-nonlinear (PNL) models $\bar{z}_i = \bar{g}_i(g_i^{\mathbf{u}}(\mathrm{pa}_i) + n_i)$. Since component-wise invertible functions $\bar{g}_i$ compose directly with the global observational map $\mathbf{f}$, the framework guarantees recovery up to component-wise invertible nonlinear transformations: $\bar{z}_i = M_j(\hat{\bar{z}}_j) + c_j$.

### Loss & Training
Without requiring prior knowledge of the true causal hierarchy, the inference framework enforces an arbitrary topological ordering $z_1 \succ z_2 \succ \dots \succ z_\ell$ by leveraging latent permutation indeterminacy. The conditional prior distribution is modeled as:
$$p(\mathbf{z}|\mathbf{u}) = \prod_{i=1}^\ell \mathcal{N}(\mu_{z_i}(\mathbf{z}_{<i} \odot \mathbf{m}_i(\mathbf{u}), \mathbf{u}), \delta^2_{z_i}(\mathbf{z}_{<i} \odot \mathbf{m}_i(\mathbf{u}), \mathbf{u}))$$
The variational posterior $q(\mathbf{z}|\mathbf{u}, \mathbf{x})$ shares the identical causal mask parameter $\mathbf{m}_i(\mathbf{u})$. The optimization objective maximizes the evidence lower bound (ELBO) with an $L_1$ structural sparsity penalty:
$$\max_{\boldsymbol{\theta}, \boldsymbol{\phi}} \mathbb{E}_{q(\mathbf{z}|\mathbf{x}, \mathbf{u})}[\log p(\mathbf{x}|\mathbf{z}, \mathbf{u})] - D_{\mathrm{KL}}(q(\mathbf{z}|\mathbf{x}, \mathbf{u}) \parallel p(\mathbf{z}|\mathbf{u})) - \gamma \sum_{i=1}^\ell \|\mathbf{m}_i(\mathbf{u})\|_1$$
where $\gamma$ governs DAG sparsity. Training is optimized using the Adam optimizer with a learning rate of $10^{-3}$.

## Key Experimental Results

### Main Results
The method was evaluated on a semi-synthetic hippocampus fMRI dataset (6 cortical regions recorded across 84 consecutive days serving as environmental conditions $\mathbf{u}$) and synthetic Gaussian additive noise benchmarks. Performance is quantified using the Mean of Pearson Correlation Coefficients (MPC) between true and estimated latents, and the Structural Hamming Distance (SHD) of the recovered causal graph.

| Method | Model Class | fMRI Mean MPC | fMRI Causal Graph SHD | Latent Independence Assumption |
|---|---|---|---|---|
| VAE | Unconstrained VAE | 0.912 ± 0.015 | - (No graph structure) | Independent |
| $\beta$-VAE | Disentangled VAE | 0.924 ± 0.018 | - (No graph structure) | Independent |
| iVAE + CD | Identifiable Noise ICA | 0.941 ± 0.012 | 7.50 ± 0.45 | Independent |
| CausalVAE | Linear SCM VAE | 0.952 ± 0.010 | 9.00 ± 0.00 | None |
| Latent Linear | Linear Causal Model | 0.965 ± 0.008 | 5.00 ± 0.28 | None |
| Polynomials | Latent Polynomial SCM | 0.977 ± 0.006 | 5.50 ± 0.25 | None |
| **Proposed (MLPs)** | Latent Additive Noise SCM | **0.981 ± 0.004** | **4.75 ± 0.22** | None |

### Ablation Study
To empirically validate the necessity of Assumption (iii), an ablation experiment was constructed on synthetic data by injecting an invariant causal link across environments ($z_i \leftarrow z_i + z_{i-1}$), preventing the causal interaction from ever vanishing.

| Experimental Configuration | Evaluated Causal Link | Condition (iii) Satisfied | Latent Recovery (MPC) | Theoretical Expectation |
|---|---|---|---|---|
| Root Node $z_1$ | No parent nodes | Naturally Satisfied | MPC > 0.99 (Linear alignment) | Fully Identifiable (Theorem 3.6a) |
| Variant Node $z_2$ (Compliant) | $z_1 \rightarrow z_2$ vanishes at $\mathbf{u}_2$ | Satisfied | MPC > 0.98 (Linear alignment) | Fully Identifiable (Theorem 3.6a) |
| Invariant Node $z_2$ (Violated) | Contains invariant $z_2 + z_1$ | **Violated** | Degrades sharply to ~0.72 | **Unidentifiable (Theorem 3.6b)** |
| Invariant Chain $z_3, z_4$ | Cascaded invariant terms | **Violated** | Degrades to 0.65 - 0.70 | **Unidentifiable (Theorem 3.6b)** |

### Key Findings
- On the resting-state fMRI hippocampus benchmark, the proposed MLP-based approach attained an MPC of 0.981 and reduced graph discovery SHD to 4.75, accurately identifying verified anatomical projections between the subiculum, entorhinal cortex, and CA1/CA3 subfields.
- CausalVAE failed to recover sparse structures and consistently output fully connected graphs across all seeds (SHD = 9.0 ± 0.0), underscoring the necessity of identifiability guarantees when uncovering latent graphs.
- On the Human3.6M real-world human motion dataset (15 motion tasks across 7 subjects defining 105 context environments $\mathbf{u}$), interventions on the 14 learned latent dimensions revealed biologically plausible motor control hierarchies (e.g., intervening on elbow latent $z_{10}$ propagated to wrist $z_{11}$, and shoulder latent $z_6$ propagated to wrist $z_7$), matching limb intersegmental dynamic control principles.

## Highlights & Insights
- **Functional framing of interventional mechanisms**: Instead of mandating known intervention targets or paired counterfactuals, the paper formalizes mechanism shifts as a local vanishing-gradient constraint on the function space, neatly unifying nonlinear ICA with causal representation learning.
- **Seamless extension from additive noise to post-nonlinear systems**: By leveraging the invertibility of post-nonlinear distortions composed with the observation decoder, the theoretical guarantees generalize directly to post-nonlinear models (PNL), drastically expanding the functional breadth of identifiable CRL.
- **Biologically plausible grounding in human motor control**: Applying CRL to multi-task human motion captures provides a fresh, compelling use case where latent factors naturally align with neuromuscular coordination primitives across varied physical tasks.

## Limitations & Outlook
- **Untestable generative assumptions**: The framework relies on the assumption that exogenous noises follow a two-parameter exponential family and that the observation mixing is an invertible diffeomorphism, properties that cannot be directly verified on empirical observational data alone.
- **Environment diversity requirements**: The nonlinear ICA foundation necessitates at least $2\ell + 1$ distinct environments with linearly independent natural parameter variations, which can be challenging to fulfill in resource-constrained or single-context datasets.
- **Topological ordering search in high dimensions**: While fixing an arbitrary autoregressive ordering avoids continuous DAG non-convex optimization traps, scaling to latent spaces with hundreds of variables while maintaining sparse mask recovery warrants further research.

## Related Work & Comparison
- **vs Latent Polynomials (Liu et al., 2024)**: Polynomial causal models suffer from exponential term proliferation and numerical instability as the latent dimension grows; the proposed MLP formulation scales stably with superior MPC and lower SHD.
- **vs CITRIS / Interventional CRL (Lippe et al., 2022; Ahuja et al., 2023)**: Prior interventional CRL paradigms require paired observations or knowledge of intervention targets; this framework operates on unpaired data under unknown intervention targets.
- **vs iVAE (Khemakhem et al., 2020)**: iVAE is restricted to recovering mutually independent latent components; the present work utilizes iVAE as an intermediate lemma to fully recover directed causal DAG interactions among latent coordinates.

## Score
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first component-wise identifiability theory for latent additive noise and post-nonlinear models under non-parametric influence shifts.
- Empirical Validation: ⭐⭐⭐⭐☆ Rigorous evaluation across high-dimensional synthetic benchmarks, fMRI data, and real Human3.6M kinematic interventions.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivations, clear illustrative examples, and clean architectural explanations.
- Impact: ⭐⭐⭐⭐⭐ Provides foundational theoretical and practical tools for deploying identifiable causal representation learning in real-world systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] LLM Interpretability with Identifiable Temporal-Instantaneous Representation](../../NeurIPS2025/causal_inference/llm_interpretability_with_identifiable_temporal-instantaneous_representation.md)
- [\[AAAI 2026\] I-CAM-UV: Integrating Causal Graphs over Non-Identical Variable Sets Using Causal Additive Models with Unobserved Variables](../../AAAI2026/causal_inference/i-cam-uv_integrating_causal_graphs_over_non-identical_variable_sets_using_causal.md)
- [\[ICML 2026\] Causal-JEPA: Learning World Models through Object-Level Latent Masking](../../ICML2026/causal_inference/causal-jepa_learning_world_models_through_object-level_latent_masking.md)
- [\[ICLR 2026\] Distributional Equivalence in Linear Non-Gaussian Latent-Variable Cyclic Causal Models](../../ICLR2026/causal_inference/distributional_equivalence_in_linear_non-gaussian_latent-variable_cyclic_causal_.md)
- [\[AAAI 2026\] Sparse Additive Model Pruning for Order-Based Causal Structure Learning](../../AAAI2026/causal_inference/sparse_additive_model_pruning_for_order-based_causal_structure_learning.md)

</div>

<!-- RELATED:END -->

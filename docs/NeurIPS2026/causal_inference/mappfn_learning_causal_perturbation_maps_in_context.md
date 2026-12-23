---
title: >-
  [Paper Note] MapPFN: Learning Causal Perturbation Maps in Context
description: >-
  [NeurIPS 2026][Others][single-cell perturbation prediction] MapPFN introduces the first prior-data fitted network for perturbation prediction by meta-learning distribution mappings on synthetic biological causal priors, enabling zero-shot adaptation to unseen biological contexts and arbitrary gene sets via in-context learning.
tags:
  - NeurIPS 2026
  - Others
  - single-cell perturbation prediction
  - in-context learning
  - prior-data fitted network (PFN)
  - causal interventions
  - conditional flow matching
date: 2026-10-30
content_hash: 3c1b8431eed91bfd
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/causal_inference/mappfn_learning_causal_perturbation_maps_in_context/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/causal_inference/mappfn_learning_causal_perturbation_maps_in_context/) for clean math rendering, diagrams, and cross-venue search.

# MapPFN: Learning Causal Perturbation Maps in Context

**Conference**: NeurIPS 2026  
**arXiv**: [2601.21092](https://arxiv.org/abs/2601.21092)  
**OpenReview**: [https://openreview.net/forum?id=skdhOj5NkC](https://openreview.net/forum?id=skdhOj5NkC)  
**Code**: [https://marvinsxtr.github.io/MapPFN](https://marvinsxtr.github.io/MapPFN)  
**Area**: Causal Inference  
**Keywords**: single-cell perturbation prediction, in-context learning, prior-data fitted network (PFN), causal interventions, conditional flow matching  
**Web**: [https://en.papernotes.org/NeurIPS2026/causal_inference/mappfn_learning_causal_perturbation_maps_in_context/](https://en.papernotes.org/NeurIPS2026/causal_inference/mappfn_learning_causal_perturbation_maps_in_context/)  

## TL;DR

MapPFN is the first prior-data fitted network for single-cell causal perturbation prediction, meta-learning mappings between observational and interventional distributions on a synthetic biological prior to adapt to unseen biological contexts and arbitrary gene sets at inference time purely through in-context learning.

## Background & Motivation

Investigating transcriptional responses in cell populations after targeted genetic knockouts via single-cell perturbation sequencing (e.g., Perturb-seq) serves as the gold-standard experimental approach to uncover gene regulatory networks (GRNs) and discover therapeutic targets. However, because sequencing destructive protocols destroy the measured cells, pre- and post-perturbation cells cannot be paired across conditions, turning treatment-effect estimation into an unpaired distribution mapping or generative modeling challenge. Contemporary virtual cell models and perturbation predictors (such as CPA, CellOT, CellFlow, Meta Flow Matching, and STATE) rely heavily on training from real wet-lab screens; nevertheless, even the largest public perturbation screens to date span only a few dozen cell lines, severely restricting generalization to unseen biological contexts.

A critical tension lies in context-dependent causal mechanics: the exact same gene knockout produces vastly divergent transcriptional responses across different cell types due to distinct underlying regulatory wiring. Existing methods only ingest unperturbed control distributions or categorical covariates at inference time, lacking any mechanism to incorporate emerging interventional experimental evidence in context to guide test-time adaptation. Furthermore, standard architectures remain rigidly tied to fixed gene input dimensions, necessitating complete retraining from scratch whenever applied to new gene sets.

This work circumvents wet-lab data scarcity by extending prior-data fitted networks (PFNs)—which amortize Bayesian inference over synthetic priors—from univariate scalar estimation to high-dimensional cellular distribution mappings, while leveraging in-context learning (ICL) to ingest multi-experiment interventional context at test time. **Core idea: frame perturbation prediction as a distribution mapping problem conditioned on interventional context, construct a synthetic biological causal prior grounded in nonlinear Hill-type differential equations, and pre-train a multimodal diffusion transformer via conditional flow matching to meta-learn posterior predictive distributions, achieving one-step adaptation to unseen biological contexts and arbitrary gene sets without retraining.**

## Method

### Overall Architecture

The input to MapPFN comprises unperturbed observational single-cell samples $\mathbf{Y}^{\text{obs}}\in\mathbb{R}^{N\times d}$ from the target biological context, an interventional context set $\mathcal{C}=\{(t_k, \mathbf{Y}_k^{\text{int}})\}_{k=1}^K$ capturing $K$ known perturbation experiments (where $t_k$ represents an atomic gene knockout intervention and $\mathbf{Y}_k^{\text{int}}\in\mathbb{R}^{M\times d}$ denotes the post-perturbation cellular expression distribution), and an unseen query intervention $t_q$. The objective is to directly generate the post-perturbation cellular expression distribution $p(\mathbf{y}_q^{\text{int}}\mid\text{do}(t_q), \mathbf{Y}^{\text{obs}}, \mathcal{C})$ without explicitly reconstructing the underlying regulatory graph.

The system operates across two distinct phases: during pre-training, synthetic causal graphs (linear SCMs or scale-free GRNs driving the SERGIO simulator) are sampled to simulate in silico gene knockouts, creating synthetic tasks $(\mathbf{Y}^{\text{obs}}, \mathcal{C}, t_q, \mathbf{Y}_q^{\text{int}})$ optimized under a conditional flow matching (CFM) objective across multimodal diffusion transformer streams; at inference time, real single-cell perturbation datasets are passed directly as context, enabling amortized posterior sampling via a single forward integration of an ordinary differential equation (ODE).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Input Data<br/>Observational cells Y_obs + context C + query t_q"] --> B["Multimodal Flow Matching Architecture<br/>Three separate modality streams + joint self-attention"]
    B --> C["Synthetic Biological Causal Prior<br/>Scale-free GRN topology + SERGIO Hill-type dynamics"]
    C --> D["Counterfactual Paired Pre-training<br/>Constant random seed simulation + noise decoupling"]
    D --> E["Test-time Augmentation<br/>Overlapping subset sampling + pooled statistical testing"]
    E --> F["Output Predictions<br/>Post-perturbation distribution Y_q_int & DEGs"]
```

### Key Designs

**1. Multimodal Flow Matching Architecture: Joint Attention over Unordered Cell Sets and Continuous Velocity Fields**

Because single-cell measurements represent unordered sets without natural sequence order or cross-condition pairing, standard sinusoidal positional encodings introduce detrimental inductive biases. MapPFN employs a Multimodal Diffusion Transformer (MMDiT) structure featuring three distinct streams for input noise, cellular expression profiles, and one-hot treatment encodings, each parameterized independently and coupled through joint self-attention layers. Sinusoidal positional encodings are discarded in favor of permutation invariance, complemented by learnable categorical embeddings that distinguish modality types, control versus interventional states, and context conditions versus query targets. The network is optimized via conditional flow matching along the linear interpolation path $\mathbf{Y}_\tau = (1-\tau)\mathbf{Y}_0 + \tau\mathbf{Y}_q^{\text{int}}$, learning a velocity field that transports initial Gaussian noise to the target post-perturbation distribution:
$$\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{\tau, \mathbf{Y}_0, \mathbf{Y}_q^{\text{int}}}\left\|v_\tau^\theta(\mathbf{Y}_\tau \mid t_q, \mathbf{Y}^{\text{obs}}, \mathcal{C}) - (\mathbf{Y}_q^{\text{int}} - \mathbf{Y}_0)\right\|_F^2$$
During inference, a numerical ODE solver (Dopri5) integrates the learned velocity field in conjunction with classifier-free guidance ($\omega=2.0$), generating post-perturbation cellular distributions in a single amortized pass.

**2. Synthetic Biological Causal Prior: Nonlinear Regulatory Dynamics and Identifiability Guarantees**

Because genuine single-cell perturbation datasets are scarce, training expressive meta-learners directly on real data leads to severe overfitting. MapPFN establishes a high-fidelity synthetic prior generator: it first samples scale-free directed acyclic graphs via preferential attachment to replicate the modularity, sparsity, and asymmetric degree distributions of real GRNs while establishing master regulators. Next, it drives SERGIO, a stochastic differential equation simulator based on the chemical Langevin equation, using nonlinear Hill functions to model cooperative transcription and saturation effects, calibrated to match 10x Chromium technical dropouts and library size distributions. While observational distributions only identify a graph's Markov equivalence class, providing an interventional context $\mathcal{C}$ with $K$ hard knockouts ($\text{do}(t)$) strictly shrinks the equivalence class, conferring provable causal identifiability advantages over purely observational baselines.

**3. Counterfactual Paired Pre-training: Decoupling Measurement Noise to Isolate Causal Transition Mechanics**

Unpaired experimental sampling across different batches introduces technical variance that obscures subtle causal perturbation effects. MapPFN addresses this in synthetic pre-training by enforcing counterfactual pairing: when simulating unperturbed control and various knockout conditions for a given GRN, the simulator's random seed is held constant. Consequently, differences between context and target distributions are driven purely by causal mechanisms rather than stochastic initialization drift in the differential equations. This counterfactual alignment removes the burden of compensating for sample mismatch, accelerating training convergence and boosting the correlation between predicted and ground-truth feature variances from ~0.6 (unpaired prior) to over 0.8.

**4. Test-time Augmentation: Scaling to Arbitrary Gene Sets Beyond Training Dimensions**

Conventional perturbation prediction models bind their input layer weights to a fixed gene dictionary, requiring retraining whenever the gene set changes. In contrast, MapPFN processes context-dependent relative expression distributions; although pre-trained on 50-gene modules, it scales to arbitrary gene sets via test-time augmentation (TTA). When evaluating on systems with 100 genes, MapPFN repeatedly samples 10 overlapping subsets of 50 genes, executes forward passes on each subset, pools predicted cells per gene across subsets, and performs Wilcoxon rank-sum differential testing. This inference-time scaling avoids all retraining costs while reducing prediction variance through ensemble averaging.

### Loss & Training

The architecture is trained under the conditional flow matching objective with condition dropout ($p=0.2$) and time steps sampled from $\tau\sim\text{LogitNormal}(0, 1)$. Optimization uses AdamW with a Warmup-Stable-Decay schedule (peak learning rate $10^{-4}$ with 1% warmup and 20% square-root cooldown) and exponential moving average (EMA, decay 0.999). Pre-training spans 50k steps on linear SCMs and 400k steps on the synthetic biological prior. When fine-tuning on real data, a lightweight 3,000-step schedule is executed ($5\times 10^{-5}$ learning rate), requiring only ~10 minutes on a single GPU.

## Key Experimental Results

### Main Results

MapPFN is evaluated across a controlled linear SCM benchmark (20 nodes) and two biologically diverse real-world CRISPR knockout single-cell datasets: a melanoma dataset (218k cells, 248 CRISPR knockouts targeting immune evasion programs, with IFN-$\gamma$ treatment as the unseen holdout context) and a leukemia THP-1 dataset (20k cells, 26 immune checkpoint knockouts). Evaluation metrics comprise Wasserstein distance ($\text{W}_2$), maximum mean discrepancy ($\text{MMD}\times 10^{-3}$), root mean squared error ($\text{RMSE}$), perturbation discrimination score ($\text{PDS}$, lower is better), magnitude ratio ($\text{MR} = d(\mathbf{Y}^{\text{obs}}, \hat{\mathbf{Y}}^{\text{int}})/d(\mathbf{Y}^{\text{obs}}, \mathbf{Y}^{\text{int}})$, optimal at 1.0), and area under the precision-recall curve for differentially expressed gene recovery ($\text{AUPRC}$).

**Table 1: Main benchmark across two real single-cell perturbation datasets (Melanoma and Leukemia)**

| Dataset | Method | $\text{W}_2$ ↓ | $\text{MMD} (\times 10^{-3})$ ↓ | $\text{RMSE}$ ↓ | $\text{PDS}$ ↓ | $\text{MR}$ | $\text{AUPRC}$ ↑ |
|---|---|---|---|---|---|---|---|
| **Melanoma** | CPA [11] | 15.57±0.10 | 140.09±0.35 | 0.13±0.00 | 0.49±0.01 | 0.68±0.01 | 0.04±0.00 |
| | CondOT [46] | 22.09±0.39 | 7.11±0.12 | 0.10±0.00 | 0.06±0.01 | 0.05±0.00 | 0.34±0.05 |
| | MFM [13] | 20.99±0.14 | 7.28±0.13 | 0.10±0.00 | 0.09±0.02 | 0.13±0.00 | 0.28±0.04 |
| | CellFlow [12] | 22.27±0.59 | 7.16±0.17 | 0.10±0.00 | 0.41±0.01 | 0.01±0.00 | 0.10±0.02 |
| | STATE [14] | 20.52±0.07 | 7.82±0.09 | 0.08±0.00 | 0.07±0.02 | 0.94±0.00 | 0.33±0.04 |
| | MapPFN (Pre-trained / Zero-shot) | 22.75±0.16 | 10.07±0.19 | 0.13±0.00 | 0.17±0.01 | 1.00±0.01 | 0.34±0.02 |
| | **MapPFN (Fine-tuned)** | **21.38±0.12** | **7.84±0.14** | **0.10±0.00** | **0.03±0.01** | **0.99±0.00** | **0.38±0.03** |
| | Identity (Lower Bound) | 22.91±0.18 | 7.90±0.17 | 0.11±0.00 | 0.51±0.02 | 0.00±0.00 | 0.04±0.01 |
| | Observed (Upper Bound) | 8.54±0.10 | 2.59±0.07 | 0.04±0.00 | 0.00±0.00 | 1.00±0.00 | 0.64±0.06 |
| **Leukemia** | CPA [11] | 12.41±0.11 | 78.74±1.27 | 0.17±0.00 | 0.50±0.02 | 0.61±0.01 | 0.15±0.01 |
| | CondOT [46] | 17.92±0.37 | 26.51±0.68 | 0.27±0.01 | 0.54±0.04 | 0.19±0.00 | 0.14±0.01 |
| | MFM [13] | 41.71±0.26 | 105.64±0.73 | 0.71±0.00 | 0.51±0.02 | 1.67±0.01 | 0.16±0.01 |
| | CellFlow [12] | 16.87±0.37 | 14.55±0.46 | 0.17±0.00 | 0.50±0.01 | 0.02±0.00 | 0.16±0.01 |
| | STATE [14] | 15.27±0.15 | 15.28±0.44 | 0.17±0.00 | 0.47±0.03 | 0.83±0.00 | 0.17±0.01 |
| | MapPFN (Pre-trained / Zero-shot) | 44.42±0.23 | 191.88±1.46 | 0.78±0.00 | 0.49±0.01 | 2.56±0.02 | 0.16±0.01 |
| | **MapPFN (Fine-tuned)** | **16.32±0.11** | **12.24±0.58** | **0.15±0.00** | **0.42±0.03** | **0.91±0.01** | **0.18±0.01** |
| | Identity (Lower Bound) | 16.72±0.18 | 13.17±0.44 | 0.14±0.01 | 0.49±0.02 | 0.00±0.00 | 0.18±0.01 |
| | Observed (Upper Bound) | 10.29±0.12 | 2.59±0.04 | 0.04±0.00 | 0.03±0.02 | 0.99±0.01 | 0.91±0.04 |

### Ablation Study

Ablation experiments on the Melanoma dataset dissect the individual contributions of the counterfactual paired prior and the interventional context:

**Table 2: Ablation study of key components on the Melanoma dataset**

| Config | $\text{W}_2$ ↓ | $\text{MMD} (\times 10^{-3})$ ↓ | $\text{RMSE}$ ↓ | $\text{PDS}$ ↓ | $\text{MR}$ | $\text{AUPRC}$ ↑ | Note |
|---|---|---|---|---|---|---|---|
| MapPFN (Pre-trained) | 22.75±0.16 | 10.07±0.19 | 0.13±0.00 | 0.17±0.01 | 1.00±0.01 | 0.34±0.02 | Full synthetic pre-trained model |
| − Counterfactual prior | 24.44±0.31 | 21.84±1.28 | 0.23±0.01 | 0.20±0.02 | 1.14±0.01 | 0.21±0.03 | Unpaired synthetic prior degrades AUPRC by 38.2% |
| − Interventional context ($\mathcal{C}=\emptyset$) | 23.78±0.16 | 15.88±0.19 | 0.20±0.00 | 0.20±0.01 | 1.10±0.01 | 0.13±0.02 | Observational data only, AUPRC drops by 61.8% |
| MapPFN (Random initialization) | 21.23±0.11 | 51.78±0.80 | 0.24±0.00 | 0.18±0.02 | 1.02±0.01 | 0.12±0.02 | Direct training on real data without prior, MMD inflates 5× |

### Key Findings

- **Interventional context is indispensable for causal recovery**: Omitting interventional evidence at test time ($\mathcal{C}=\emptyset$) slumps the DEG AUPRC from 0.34 to 0.13 (-61.8%), confirming that observational data alone fails to resolve causal ambiguity, whereas interventional contexts actively reduce the Markov equivalence class.
- **Prevailing baselines suffer from identity collapse**: The Magnitude Ratio (MR) exposes that CondOT, CellFlow, and MFM yield ratios below 0.15 (CellFlow reaching 0.01), merely reproducing unperturbed control distributions. MapPFN is the only method achieving an MR near 1.00, faithfully matching perturbation scale.
- **Synthetic pre-training yields strong zero-shot transfer**: Pre-trained exclusively on synthetic simulations, zero-shot MapPFN scores 0.34 AUPRC on melanoma, matching STATE (0.33) trained directly on real single-cell data. A brief 10-minute fine-tuning further lifts performance to 0.38, establishing new state-of-the-art results across both datasets.

## Highlights & Insights

- **Extending PFNs to high-dimensional generative distribution mapping**: Prior PFNs handled tabular prediction or one-dimensional causal effects. MapPFN proves that PFNs can amortize Bayesian inference over complex cellular distributions by integrating flow matching and diffusion transformers.
- **Decoupling virtual cell pre-training from wet-lab bottlenecks**: By synthesizing diverse causal topologies via scale-free GRNs and Hill kinetics, MapPFN establishes that generalizable transcriptional perturbation dynamics can be learned in silico before seeing real biological data.
- **Inference-time scaling to arbitrary gene sets**: Via Test-Time Augmentation (TTA), MapPFN bypasses the rigid input dimension limits of standard neural networks, offering a versatile blueprint for foundation models in computational biology.

## Limitations & Future Work

- **Hard knockout assumption**: The synthetic prior assumes clean, complete gene knockouts, hindering direct deployment to partial transcriptional suppression screens like CRISPRi.
- **Single-gene focus**: The current formulation does not support multigene combinatorial interventions or pharmacological small-molecule perturbations with complex dose-response dynamics.
- **Computational scalability to genome-wide spaces**: Scaling beyond 100 genes toward genome-scale profiles (20,000+ genes) requires significantly faster differential equation solvers and wider tokenization schemes.

## Related Work & Insights

- **vs CPA / CellFlow / CellOT**: Standard generative OT and flow-based models rely on fixed cell-line labels and cannot adjust to new biological environments without full retraining; MapPFN adapts on the fly using in-context interventional examples.
- **vs Meta Flow Matching (MFM) / STATE**: While MFM and STATE condition on unperturbed populations, they cannot exploit interventional distributions, frequently collapsing toward identity mappings; MapPFN leverages joint attention over interventional context sets.
- **vs Do-PFN / CausalPFN**: Existing causal PFN architectures estimate scalar treatment effects (ATE/CATE) from observational samples; MapPFN is the first to achieve population-level distribution generation under interventional conditioning.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ First framework adapting Prior-data Fitted Networks to distribution-level single-cell perturbation prediction via in-context learning.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Rigorous evaluation spanning synthetic SCMs, extensive ablations, and two real-world perturbation atlases, though limited to 50–100 gene dimensions.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formulations, clean narrative progression, and well-designed comparative figures.
- Value: ⭐⭐⭐⭐⭐ Establishes a promising new paradigm combining synthetic causal priors with in-context adaptation for virtual cell modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] learning causal orderings for in-context tabular prediction](https://en.papernotes.org/NeurIPS2026/causal_inference/learning_causal_orderings_for_in_context_tabular_prediction/)
- [\[NeurIPS 2025\] Do-PFN: In-Context Learning for Causal Effect Estimation](../../NeurIPS2025/causal_inference/do-pfn_in-context_learning_for_causal_effect_estimation.md)
- [\[CVPR 2026\] Retrieving Counterfactuals Improves Visual In-Context Learning](../../CVPR2026/causal_inference/retrieving_counterfactuals_improves_visual_in-context_learning.md)
- [\[NeurIPS 2026\] Causal Multi-Task Demand Learning](https://en.papernotes.org/NeurIPS2026/causal_inference/causal_multi_task_demand_learning/)
- [\[NeurIPS 2026\] Learning Deployable Causal Action Geometry under Temporal Non-Stationarity](https://en.papernotes.org/NeurIPS2026/causal_inference/learning_deployable_causal_action_geometry_under_temporal_non_stationarity/)

</div>

<!-- RELATED:END -->

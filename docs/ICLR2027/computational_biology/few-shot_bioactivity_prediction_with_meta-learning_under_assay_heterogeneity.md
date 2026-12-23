---
title: >-
  [Paper Note] Few-Shot Bioactivity Prediction with Meta-Learning under Assay Heterogeneity
description: >-
  [ICLR 2027][Computational Biology][Few-Shot Bioactivity Prediction] MetaHeta addresses meta-learning degradation under assay heterogeneity by conditioning predictions on related auxiliary assays through a parameter-sharing hybrid Transformer Neural Process combining exact context attention and FAVOR+ linear auxiliary attention, outperforming baselines on FS-Mol and BindingDB retrospective Bayesian optimization.
tags:
  - ICLR 2027
  - Computational Biology
  - Few-Shot Bioactivity Prediction
  - Meta-Learning
  - Neural Processes
date: 2026-12-19
content_hash: 3c9432c85c14cc49
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/computational_biology/few-shot_bioactivity_prediction_with_meta-learning_under_assay_heterogeneity/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/computational_biology/few-shot_bioactivity_prediction_with_meta-learning_under_assay_heterogeneity/) for clean math rendering, diagrams, and cross-venue search.

# Few-Shot Bioactivity Prediction with Meta-Learning under Assay Heterogeneity

**Conference**: ICLR 2027  
**arXiv**: [2610.07079](https://arxiv.org/abs/2610.07079)  
**OpenReview**: [https://openreview.net/forum?id=1kO8b2U6Uj](https://openreview.net/forum?id=1kO8b2U6Uj)  
**Area**: Computational Biology  
**Keywords**: Few-Shot Bioactivity Prediction, Meta-Learning, Assay Heterogeneity, Neural Processes, Linear Attention  
**Web**: [https://en.papernotes.org/ICLR2027/computational_biology/few-shot_bioactivity_prediction_with_meta-learning_under_assay_heterogeneity/](https://en.papernotes.org/ICLR2027/computational_biology/few-shot_bioactivity_prediction_with_meta-learning_under_assay_heterogeneity/)  

## TL;DR
This paper systematically demonstrates that meta-training task heterogeneity degrades few-shot bioactivity prediction across meta-learning families and introduces MetaHeta, a parameter-sharing Transformer Neural Process that conditions predictions on related auxiliary assays using exact context self-attention and FAVOR+ linear auxiliary self-attention, achieving leading performance on FS-Mol and retrospective Bayesian optimization over BindingDB.

## Background & Motivation
Accurately predicting compound bioactivity is a central bottleneck in early-stage drug discovery, where wet-lab measurements are costly and individual assays often contain too few data points to train standalone models. Meta-learning provides a principled way to share statistical structure across assays without naively pooling their measurements, spanning gradient-based methods such as MAML, deep kernel Gaussian processes such as ADKF-IFT and DKT, and amortized inference models such as Transformer Neural Processes (TNPs) and Prior-Data Fitted Networks (PFNs).

However, large-scale bioactivity databases such as ChEMBL and BindingDB aggregate highly heterogeneous assays that vary across biological targets, experimental conditions, endpoints ($K_i$, $\mathrm{IC}_{50}$, $K_d$), and protocols. From a Bayesian perspective, training a standard meta-learner on a heterogeneous meta-dataset induces an overly broad shared prior; when adapting to a new assay with only 4 to 32 context compounds, the scarce task-specific evidence is insufficient to concentrate the posterior onto the relevant assay regime. Prior studies have even noted that a naive context-ignoring pooled baseline (Frequent Hitters) can outperform established meta-learners, yet how assay heterogeneity systematically harms meta-learning—and how to incorporate related assay data scalably—remained underexplored.

Using a controlled semi-synthetic benchmark grounded in the kinase phylogenetic hierarchy, the authors first verify that progressively increasing meta-training heterogeneity degrades performance across nearly all tested meta-learning methods and context sizes. Motivated by this failure mode, the paper models assays as arising from a mixture of latent assay regimes rather than a single global prior. **Core idea: introduce MetaHeta, which conditions target-assay predictions on auxiliary datasets from related assays—retrieved flexibly via target identity, protein homology, or natural-language assay description similarity—using a parameter-sharing dual-branch TNP that pairs exact self-attention over scarce task context with FAVOR+ linear self-attention over large auxiliary datasets.**

## Method

### Overall Architecture
MetaHeta formulates each assay $\tau$ as a regression task mapping molecular representations to continuous bioactivity values, learning a posterior predictive distribution $p_\theta(Y^T \mid X^T, \mathcal{D}^C, \mathcal{D}^{\mathrm{aux}})$ conditioned on a small task-specific context set $\mathcal{D}^C$ and a collection of related auxiliary assay datasets $\mathcal{D}^{\mathrm{aux}}$. The pipeline proceeds in three stages: first, related auxiliary assays are retrieved from the meta-dataset according to available domain information (target identity, homologous target family, or text description embeddings) and placed into a canonical order; second, context points, activity-masked target inputs, and concatenated auxiliary observations tagged with task-of-origin indicators are embedded through a shared MLP; third, a stack of coupled TNP encoder layers performs hybrid self-attention and cross-attention before a decoder MLP outputs a mean-field Gaussian predictive distribution. When $\mathcal{D}^{\mathrm{aux}} = \varnothing$, the auxiliary branch is skipped and the model reduces to a standard TNP.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    IN["Context set, target molecules<br/>and meta-dataset assay pool"] --> A["Flexible Assay Relatedness Retrieval<br/>Target / Homology / PubMedBERT Text"]
    A --> B["Shared Embedding with Task Indicators<br/>Canonical sort, concat aux, mask target y=0"]
    subgraph ENC["Parameter-Sharing Hybrid Attention Encoder"]
        direction TB
        C1["Auxiliary Branch: FAVOR+ Linear Self-Attention"]
        C2["Context Branch: Exact Softmax Self-Attention"]
        C3["Context-to-Aux Cross-Attention<br/>and Target-to-Context Cross-Attention"]
        C1 --> C3
        C2 --> C3
    end
    B --> C1
    B --> C2
    C3 --> OUT["Output Decoder MLP<br/>Mean-Field Gaussian Predictive Distribution"]
```

### Key Designs

**1. Flexible Assay Relatedness Retrieval: tightening the broad heterogeneous prior with auxiliary assays**

Because a heterogeneous meta-dataset induces a broad mixture prior that scarce context cannot easily narrow down, conditioning on auxiliary assays drawn from the same latent assay regime provides additional evidence about the target regime. Extending prior theoretical analysis to a hierarchical protein-family structure (Proposition 1), the authors show that even auxiliary assays from homologous proteins cannot worsen—and in expectation improve—the KL divergence to the true protein-specific posterior predictive distribution:

$$\mathbb{E}_{\xi_{\mathrm{family}},\xi_{\mathrm{prot}},\mathcal{D}^C,\mathcal{D}^{\mathrm{aux}}}\!\left[\mathrm{KL}\!\left(p_{\xi_{\mathrm{prot}}}(y \mid x,\mathcal{D}^C)\,\|\,p(y \mid x,\mathcal{D}^C,\mathcal{D}^{\mathrm{aux}})\right)\right] \le \mathbb{E}_{\xi_{\mathrm{family}},\xi_{\mathrm{prot}},\mathcal{D}^C}\!\left[\mathrm{KL}\!\left(p_{\xi_{\mathrm{prot}}}(y \mid x,\mathcal{D}^C)\,\|\,p(y \mid x,\mathcal{D}^C)\right)\right]$$

To make this practical across varying levels of metadata availability, MetaHeta supports three progressively more general relatedness definitions. When target identity is known and well-sampled, auxiliary datasets sharing the same target are selected and ordered by decreasing average 5-nearest-neighbor Tanimoto similarity on molecular inputs. For understudied targets lacking same-target data, auxiliary tasks are sampled from homologous proteins within the same family (e.g., EPHA assays assisting EPHB targets). When structured target annotations are unavailable or noisy, each natural-language assay description is embedded with PubMedBERT, and assays whose cosine similarity $s_{\tau,\tau'}$ meets a threshold $\gamma$ are retrieved (capped at 5 auxiliary datasets per task, each subsampled to at most 512 observations).

**2. Shared Embedding with Task Indicators: bottleneck-free auxiliary concatenation with permutation invariance**

In real bioactivity collections, the auxiliary set $\mathcal{D}^{\mathrm{aux}}$ varies widely in size and may frequently be empty. Dedicating separate parameters exclusively to auxiliary data would leave them starved of gradient updates whenever $\mathcal{D}^{\mathrm{aux}} = \varnothing$, whereas pooling auxiliary observations without origin markers would conflate distinct assay scales and protocols. MetaHeta therefore embeds context observations, target inputs (with activities masked to 0), and auxiliary observations using a single shared input MLP, while appending a one-hot task-of-origin indicator $e_j$ to each observation. Concatenating all auxiliary datasets into one flat sequence enables direct observation-level interaction across different auxiliary assays, avoiding the Perceiver pseudo-token bottleneck used by ICICL-TNP.

To ensure predictions remain invariant to both datapoint order within each dataset and the ordering of datasets in $\mathcal{D}^{\mathrm{aux}}$, task-of-origin indicators are assigned according to a canonical sorting rule (such as decreasing similarity or activity variance). Proposition 2 proves that, with fixed FAVOR+ random features at inference time, this canonical assignment combined with permutation-equivariant self-attention and order-invariant cross-attention guarantees strict invariance to both intra-dataset and inter-dataset permutations.

**3. Parameter-Sharing Hybrid Attention Encoder: scaling to large auxiliary sets while preserving exact context attention**

Concatenated auxiliary datasets can easily reach thousands of observations, making quadratic softmax self-attention prohibitive, whereas the task-specific context set is small (4 to 32 compounds) and carries the highest-value signal for adapting to the exact target assay. MetaHeta resolves this asymmetry with two coupled TNP-style branches inside every encoder layer that share the same attention projection weights while using different self-attention operators: exact softmax self-attention on the context branch and FAVOR+ linear-time self-attention (via positive orthogonal random features) on the auxiliary branch.

Because FAVOR+ constructs a positive feature map $\phi(\cdot)$ that provides an unbiased estimator of the softmax kernel, $\mathbb{E}[\phi(u)^\top \phi(v)] = \exp(u^\top v)$, both branches target the same underlying attention operation under shared parameters and receive consistent training signal even when auxiliary data are absent. Within each layer, context representations attend to auxiliary representations via multi-head cross-attention, and target representations then attend to the augmented context before a single-layer decoder MLP outputs the Gaussian mean and standard deviation.

### Loss & Training
MetaHeta is trained end-to-end by minimizing the negative log-likelihood on target observations, $\mathcal{L}_{\mathrm{NLL}} = -\log p_\theta(Y^T \mid X^T, \mathcal{D}^C, \mathcal{D}^{\mathrm{aux}})$. On the controlled kinase benchmark, all methods use 1024-bit radius-2 Morgan fingerprints; MetaHeta uses 6 attention layers of width 128 (8 heads, dropout 0.25) trained for 10 epochs with AdamW (learning rate $10^{-4}$, weight decay $0.01$, 10% cosine warm-up, meta-batch size 32). On FS-Mol, molecules are encoded with Hyformer embeddings and the network scales to 8 layers of width 256 (8 heads, decoder width 128), trained for 100 epochs with learning rate $3\times 10^{-4}$, meta-batch size 16, and default similarity threshold $\gamma = 0.5$. For few-shot evaluation at $|\mathcal{D}^C| \in \{4, 8, 16, 32\}$, separate models are trained and checkpoint-selected by lowest validation NLL for each fixed context size; for retrospective Bayesian optimization, context sizes are sampled uniformly from $\{4, \dots, 32\}$ during training to match the growing acquisition history.

## Key Experimental Results

### Main Results
On the real-world **FS-Mol** benchmark (derived from ChEMBL), MetaHeta is evaluated using out-of-sample $R^2_{\mathrm{os}}$ (higher is better) and NLL (lower is better) across four few-shot context sizes. MetaHeta ranks first in 7 of 8 metric–context combinations, ranks second in the remaining one, and is the only method that outperforms Frequent Hitters across all context sizes.

| Method | C=4 NLL ↓ | C=4 $R^2_{\mathrm{os}}$ ↑ | C=8 NLL ↓ | C=8 $R^2_{\mathrm{os}}$ ↑ | C=16 NLL ↓ | C=16 $R^2_{\mathrm{os}}$ ↑ | C=32 NLL ↓ | C=32 $R^2_{\mathrm{os}}$ ↑ |
|--------|-----------|---------------------------|-----------|---------------------------|------------|----------------------------|------------|----------------------------|
| TNP | 7.406 | -0.070 | 2.381 | -0.048 | 1.537 | 0.153 | 1.303 | 0.199 |
| ICICL-TNP | 2.291 | 0.069 | 1.786 | 0.117 | 1.485 | 0.155 | 1.362 | 0.131 |
| ANP | 8.020 | -0.048 | 2.718 | -0.071 | 1.697 | 0.056 | 1.418 | 0.131 |
| CNP | 5.945 | -0.176 | 2.399 | -0.013 | 1.715 | 0.063 | 1.472 | 0.120 |
| ADKF-IFT | 22.605 | 0.060 | 4.509 | 0.110 | 2.235 | 0.173 | 1.582 | **0.265** |
| DKT | 37.880 | 0.022 | 6.682 | 0.068 | 3.075 | 0.148 | 2.059 | 0.224 |
| TabPFNv3 | - | 0.026 | - | 0.037 | - | 0.073 | - | 0.111 |
| TabICLv2 | - | -0.011 | - | -0.008 | - | -0.018 | - | 0.010 |
| ST-MAML | - | -0.048 | - | 0.043 | - | 0.061 | - | 0.062 |
| Frequent Hitters | - | 0.086 | - | 0.095 | - | 0.123 | - | 0.131 |
| RF-$\mathcal{D}^{\mathrm{aux}}$ | - | -0.228 | - | -0.196 | - | -0.194 | - | -0.213 |
| **MetaHeta** | **2.216** | **0.129** | **1.765** | **0.140** | **1.466** | **0.187** | **1.277** | 0.228 |

In the homologous-target transfer experiment (meta-trained solely on EPHA kinase tasks and evaluated on unseen EPHB tasks using EPHA assays as auxiliary data), performance is measured as the fraction of exact GP oracle performance, $F_{\mathrm{NLL}}$ and $F_{R^2_{\mathrm{os}}}$ (1.0 equals oracle). MetaHeta matches or outperforms every baseline across all context sizes, with the largest gains at C=4:

| Method | C=4 $F_{\mathrm{NLL}}$ ↑ | C=4 $F_{R^2_{\mathrm{os}}}$ ↑ | C=8 $F_{\mathrm{NLL}}$ ↑ | C=8 $F_{R^2_{\mathrm{os}}}$ ↑ | C=16 $F_{\mathrm{NLL}}$ ↑ | C=16 $F_{R^2_{\mathrm{os}}}$ ↑ | C=32 $F_{\mathrm{NLL}}$ ↑ | C=32 $F_{R^2_{\mathrm{os}}}$ ↑ |
|--------|--------------------------|-------------------------------|--------------------------|-------------------------------|---------------------------|--------------------------------|---------------------------|--------------------------------|
| TNP | 0.611 | -0.077 | 0.827 | 0.110 | 0.900 | 0.226 | 0.931 | 0.309 |
| CNP | 0.609 | 0.124 | 0.827 | 0.156 | **0.901** | 0.252 | 0.930 | 0.313 |
| ADKF-IFT | 0.262 | 0.028 | 0.760 | 0.079 | 0.882 | 0.174 | 0.925 | 0.282 |
| MAML | - | -0.101 | - | 0.108 | - | 0.257 | - | 0.314 |
| **MetaHeta** | **0.829** | **0.501** | **0.882** | **0.346** | **0.901** | **0.327** | **0.934** | **0.333** |

In **retrospective Bayesian optimization** across 8 patent-derived BindingDB assays (initialized with 4 weakly active compounds from a single Bemis–Murcko scaffold below the 25th activity percentile and run for 10 rounds with LogEI), MetaHeta achieves an average rank of **1.875**—far ahead of runner-up TabPFN (4.000), TNP (4.375), ICICL-TNP (5.000), and a task-specific GP (7.750)—and is the only method to identify top-5% active compounds in all 8 assays.

### Ablation Study
On FS-Mol, the authors ablate the description similarity threshold $\gamma$, randomized auxiliary assignment (MetaHeta-R), and auxiliary dataset count $|\mathcal{D}^{\mathrm{aux}}|$:

| Config | C=4 NLL ↓ | C=4 $R^2_{\mathrm{os}}$ ↑ | C=16 NLL ↓ | C=16 $R^2_{\mathrm{os}}$ ↑ | C=32 NLL ↓ | C=32 $R^2_{\mathrm{os}}$ ↑ | Note |
|--------|-----------|---------------------------|------------|----------------------------|------------|----------------------------|------|
| MetaHeta ($\gamma=0.5$) | **2.216** | **0.129** | **1.466** | **0.187** | **1.277** | **0.228** | full model (default) |
| MetaHeta ($\gamma=0.7$) | 2.325 | 0.127 | 1.476 | 0.179 | **1.277** | 0.223 | mild drop at small context |
| MetaHeta ($\gamma=0.8$) | 2.469 | 0.119 | 1.497 | 0.170 | 1.295 | 0.218 | fewer tasks retain valid auxiliary assays |
| MetaHeta ($\gamma=0.9$) | 4.423 | 0.098 | 1.585 | 0.151 | 1.422 | 0.204 | many tasks lose all auxiliary data; sharp NLL rise |
| MetaHeta-R (shuffled) | 2.438 | -0.256 | 1.606 | 0.099 | 1.363 | 0.185 | random pairing collapses C=4 $R^2_{\mathrm{os}}$ |

### Key Findings
- **Heterogeneity systematically hurts standard meta-learning**: On the controlled kinase benchmark, adding 5,000 same-subfamily EPHA tasks improves $F_{R^2_{\mathrm{os}}}$ in 25 of 28 method–context combinations, whereas adding 5,000 non-EPHA tyrosine kinase (TK) or non-TK tasks degrades performance in 24 and 26 cases, respectively (with non-TK worse than TK in 23 comparisons). Even when trained under the most heterogeneous EPHA+non-TK regime, MetaHeta outperforms all baselines trained under the most favorable homogeneous regime.
- **Relatedness signal matters and naive pooling fails**: Shuffling auxiliary assignments (MetaHeta-R) drops C=4 $R^2_{\mathrm{os}}$ from 0.129 to -0.256, confirming that PubMedBERT assay-description similarity captures predictive task relatedness. Meanwhile, RF-$\mathcal{D}^{\mathrm{aux}}$ yields negative $R^2_{\mathrm{os}}$ (~-0.20) across all context sizes, showing that directly pooling related assays into a standard regressor fails due to inter-assay bias.
- **Strong gains from a single auxiliary assay with low marginal cost**: Conditioning on just 1 auxiliary assay yields most of the $R^2_{\mathrm{os}}$ gain, while adding up to 5 assays continues to lower NLL by refining uncertainty calibration. Although the first auxiliary dataset increases inference time by roughly 2.3–2.5×, each additional dataset adds only ~3 seconds (~20% overhead from 1 to 5), allowing MetaHeta to process 5 auxiliary datasets faster than ICICL-TNP processes a single one.
- **Value of exact context attention at larger context sizes**: As context grows from 16 to 32, ICICL-TNP suffers an $R^2_{\mathrm{os}}$ drop (0.155 → 0.131), whereas MetaHeta improves steadily (0.187 → 0.228). At C=32, ADKF-IFT still edges out MetaHeta in point-prediction $R^2_{\mathrm{os}}$ (0.265 vs. 0.228), while MetaHeta retains a decisive advantage in probabilistic calibration (NLL 1.277 vs. 1.582).

## Highlights & Insights
- **Controlled semi-synthetic benchmark decoupling data volume from heterogeneity**: By fitting exact kinase GPs to PKIS2 data and holding sampled task sizes and molecular inputs fixed across regimes, the authors isolate functional task heterogeneity cleanly, providing rigorous empirical proof that adding more training tasks can harm meta-learning.
- **Unbiased kernel-aligned parameter sharing (Exact + FAVOR+)**: Sharing projection weights between exact softmax self-attention (context) and FAVOR+ linear self-attention (auxiliary) solves both the empty-auxiliary gradient starvation problem and quadratic memory scaling in one clean design, offering a reusable blueprint for multi-scale Neural Processes.
- **Unified retrieval interface from biological hierarchy to free-text protocols**: Grounding auxiliary retrieval in PubMedBERT embeddings of assay descriptions bridges theoretical mixture-prior conditioning and messy real-world chemical databases, a strategy directly transferable to materials testing and multi-site biomedical assays with rich protocol text.

## Limitations & Future Work
- **Fixed auxiliary-dataset capacity**: Encoding task identity via one-hot indicators fixes the maximum number of auxiliary datasets in the input dimension at training time (though training with a conservative upper bound and subsampling at inference mitigates this in practice).
- **Gap between exact Bayesian guarantees and heuristic retrieval**: Proposition 1 assumes exact Bayesian posterior predictive distributions and conditional independence given the protein component, so it does not strictly guarantee monotonic gains for finite-capacity neural networks paired with heuristic text similarity.
- **Richer multimodal and multi-level relatedness**: Current retrieval relies on static cosine similarity over text descriptions with a single threshold $\gamma$; incorporating protein sequence/structure embeddings, learned retrievers, multi-level phylogenetic hierarchies, or hybrid local-kernel adaptation at larger context sizes are promising directions.

## Related Work & Insights
- **vs ICICL-TNP (Ashman et al., 2024)**: Both methods condition a coupled TNP on auxiliary datasets to approximate regime-specific posteriors, but ICICL-TNP compresses context and each auxiliary dataset into separate Perceiver pseudo-token sets, limiting inter-auxiliary interaction to indirect hops. MetaHeta concatenates auxiliary observations with one-hot origin indicators under FAVOR+ while keeping exact context attention, achieving faster inference and better scaling to C=32 at the cost of a fixed maximum auxiliary count.
- **vs ADKF-IFT / DKT (Chen et al., 2023; Patacchiola et al., 2020)**: Deep kernel GPs excel at point prediction when sufficient context is present (C=32), but produce severely miscalibrated uncertainties at C=4–8 (FS-Mol NLL of 22.6–37.9). MetaHeta leverages related assays to tighten the prior, yielding dramatically better calibration and retrospective Bayesian optimization performance in ultra-low-data regimes.
- **vs ST-MAML and Mixture Meta-Learners (Wang et al., 2022; Yao et al., 2019)**: Prior heterogeneity-aware meta-learners either pre-specify discrete task clusters or infer latent task embeddings solely from the scarce context set. Because bioactivity assays form overlapping regimes that resist discrete clustering, conditioning directly on retrieved auxiliary data bypasses ill-posed task inference from 4 observations.
- **vs Tabular Foundation Models (TabPFNv3 / TabICLv2)**: General-purpose tabular foundation models underperform heavily on FS-Mol at small context sizes, confirming that broad synthetic priors cannot substitute for domain-relevant auxiliary conditioning in molecular activity prediction.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Well-motivated problem framing backed by controlled heterogeneity experiments, hierarchical theoretical justification, and an elegant shared-weight exact+linear TNP architecture.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation spanning controlled kinase heterogeneity, homologous-target transfer, ChEMBL/FS-Mol, BindingDB retrospective Bayesian optimization, and thorough runtime/threshold/shuffle ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative progression, transparent architectural trade-offs, and well-documented experimental protocols and proofs.
- Value: ⭐⭐⭐⭐☆ Directly useful for ultra-low-data drug discovery and Bayesian optimization, with an architectural pattern easily adaptable to other heterogeneous scientific regression tasks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] CalibHyper: Chance-Corrected Relational Hypergraphs for Few-Shot Molecular Property Prediction](calibhyper_chance-corrected_relational_hypergraphs_for_few-shot_molecular_proper.md)
- [\[ICLR 2027\] Scalable Diffusion SBI for Compositional Inference under Simulator Misspecification](scalable_diffusion_sbi_for_compositional_inference_under_simulator_misspecificat.md)
- [\[AAAI 2027\] DiscoMol: A Novel Meta-Learning Framework for Discovering Training Rules of Molecular Property Predictors](../../AAAI2027/computational_biology/discomol_a_novel_meta-learning_framework_for_discovering_training_rules_of_molec.md)
- [\[ICLR 2026\] Meta-Learning Theory-Informed Inductive Biases using Deep Kernel Gaussian Processes](../../ICLR2026/computational_biology/meta-learning_theory-informed_inductive_biases_using_deep_kernel_gaussian_proces.md)
- [\[ICLR 2027\] KoopCell: Koopman-Based Generative Model for Learning Single-Cell Dynamics from Distribution Snapshots](koopcell_koopman-based_generative_model_for_learning_single-cell_dynamics_from_d.md)

</div>

<!-- RELATED:END -->

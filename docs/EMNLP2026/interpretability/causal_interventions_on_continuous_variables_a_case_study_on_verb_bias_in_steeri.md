---
title: >-
  [Paper Note] Causal Interventions on Continuous Variables: A Case Study on Verb Bias in Steering LLMs
distinctions: [Oral]
description: >-
  [EMNLP 2026][Interpretability][Causal Interventions] This paper introduces a general framework for performing causal interventions on continuous variables in language model representations, showing that steering vectors causally encode continuous verb bias to modulate downstream syntactic preferences while highlighting the limitations of additive steering vectors in capturing the dynamic error-driven updates of in-context learning.
tags:
  - "EMNLP 2026"
  - "Interpretability"
  - "Causal Interventions"
  - "Continuous Variables"
  - "Steering Vectors"
  - "Verb Bias"
  - "In-Context Learning"
content_hash: 498d0d6ffc01b4ea
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/interpretability/causal_interventions_on_continuous_variables_a_case_study_on_verb_bias_in_steeri/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/interpretability/causal_interventions_on_continuous_variables_a_case_study_on_verb_bias_in_steeri/) for clean math rendering, diagrams, and cross-venue search.

# Causal Interventions on Continuous Variables: A Case Study on Verb Bias in Steering LLMs

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.989/)  
**Code**: [https://github.com/herbert-zhou/contVar_intervention_ICL.git](https://github.com/herbert-zhou/contVar_intervention_ICL.git)  
**Area**: Interpretability  
**Keywords**: Causal Interventions, Continuous Variables, Steering Vectors, Verb Bias, In-Context Learning  
**Web**: [https://en.papernotes.org/EMNLP2026/interpretability/causal_interventions_on_continuous_variables_a_case_study_on_verb_bias_in_steeri/](https://en.papernotes.org/EMNLP2026/interpretability/causal_interventions_on_continuous_variables_a_case_study_on_verb_bias_in_steeri/)  

## TL;DR
This paper introduces a general framework for performing causal interventions on continuous variables in language model representations, showing that steering vectors causally encode continuous verb bias to modulate downstream syntactic preferences while highlighting the limitations of additive steering vectors in capturing the dynamic error-driven updates of in-context learning.

## Background & Motivation
Causal interpretability methods have emerged as a powerful tool for discovering internal representations and computational mechanisms in large language models by localizing features within hidden states and verifying their roles via targeted interventions. However, the vast majority of prior work has focused strictly on discrete properties, such as grammatical number, relative clause boundaries, nominal case, or filler-gap dependencies. Many critical aspects of human language and conceptual knowledge are inherently graded and continuous. Although previous studies have explored varying intervention strengths—such as activation scaling along discrete directions—the underlying target variable remained discrete. A principled methodology for localizing genuine continuous variables and steering representations toward specific counterfactual scalar values has been lacking.

In psycholinguistics, structural priming—the tendency for speakers to reuse recently encountered syntactic structures—provides a well-understood domain for continuous lexical influence through verb bias. In dative alternation, ditransitive verbs can appear in either the double object (DO) or prepositional dative (PD) structure with a continuously varying preference. Recent perspectives conceptualize structural priming as a form of in-context learning (ICL) driven by implicit error-based adaptation, known as the inverse frequency effect (IFE): less expected verb-structure combinations induce stronger priming effects. While additive steering vectors (or task/function vectors) have become a standard approach to compactly capture ICL task representations, it remains unclear whether they causally represent continuous verb bias and whether they truly reproduce the dynamic, error-driven update mechanisms of ICL.

To bridge this gap and extend causal interpretability to continuous dimensions, this work investigates whether graded linguistic features can be causally manipulated within steering vectors. **Core idea: by combining PCA dimensionality reduction with standardized generalized regression, the method localizes a low-dimensional subspace for continuous variables and performs minimal $L_2$-norm counterfactual edits along the regression direction, establishing the causal role of continuous verb bias in steering vectors while exposing the structural limitations of additive steering in reproducing error-driven ICL updates.**

## Method

### Overall Architecture
The proposed approach consists of four sequential stages: extracting additive steering vectors from in-context demonstration sequences of specific verb-structure pairs; projecting the high-dimensional activations into a lower-dimensional PCA subspace with Z-score normalization; fitting a generalized regression model to identify the causal one-dimensional direction and computing a minimal $L_2$-norm counterfactual edit toward a specified target value; and projecting the edited vector back into the original activation space for injection into zero-shot target sentences.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: N ICL prime sequences<br/>Verb & structure pair ⟨v, s⟩"] --> B["Steering Vector Extraction<br/>Mean hidden state θ at verb position"]
    B --> C["PCA Projection & Z-Score Normalization<br/>Retain high-variance principal components"]
    C --> D["Continuous Variable Regression<br/>Beta regression / OLS direction fitting"]
    D --> E["Minimal-Norm Counterfactual Edit<br/>Project target along βS direction"]
    E --> F["Inverse Normalization & Inverse PCA<br/>Reconstruct counterfactual steering vector h'"]
    F --> G["Injection into Zero-Shot Target Sentences<br/>Measure downstream PD preference shift"]
```

### Key Designs
**1. Continuous Variable Localization and Standardized Regression: Constructing an Isotropic Basis for Stable Direction Finding**
Fitting a regression model directly in the unconstrained activation space (5,120 dimensions in Llama-2-13B) on continuous labels risks overfitting to sample-specific noise, especially when the number of activation vectors (2,200) vastly exceeds the number of unique verb bias values (22 distinct verbs). The method first applies PCA to project vectors $h_i \in \mathbb{R}^d$ into a lower-dimensional subspace $z_i \in \mathbb{R}^k$ ($k=50$), and then standardizes each coordinate to zero mean and unit variance:
$$\tilde{z}_{ij} = \frac{z_{ij} - \mu_j}{\sigma_j}$$
On these normalized coordinates, bounded continuous variables like verb bias $b_v \in (0, 1)$ are modeled using Beta regression with link function $g(\hat{y}_i) = \hat{\eta}_i = \beta_0 + \beta^\top \tilde{z}_i$, whereas unbounded variables use Ordinary Least Squares (OLS). The resulting regression vector $\beta$ defines the direction along which the continuous target value changes monotonically.

**2. Minimal $L_2$-Norm Counterfactual Editing: Targeted Geometrical Projection to Scalar Target Values**
Unlike linear concept erasure techniques (such as LEACE or INLP) which aim to nullify linear mutual covariance ($\text{Cov}(h', y) = 0$), this method sets the representation to a specific counterfactual target value $y^*_i$. On the prediction scale, the target corresponds to $\eta^*_i = g(y^*_i)$ (or $\eta^*_i = y^*_i$ under OLS). To preserve non-target information, the minimal $L_2$-norm update is solved analytically restricted to a subset of influential dimensions $S$ (the top 5 PCs ranked by absolute coefficient magnitude):
$$\Delta \tilde{z}_i = \frac{\eta^*_i - \hat{\eta}_i}{\|\beta_S\|_2^2} \beta_S$$
The edited normalized vector is $\tilde{z}'_i = \tilde{z}_i + \alpha \Delta \tilde{z}_i$ (with scaling factor $\alpha=1.0$), which is subsequently mapped back to the original activation space via $h'_i = \text{PCA}^{-1}(\sigma \odot \tilde{z}'_i + \mu)$. This ensures edits strictly follow natural, high-variance directions without causing dense unconstrained perturbations.

**3. Counterfactual Conditions for Verb Bias and Signed Error Signals: Decoupling Transient Activation from Error-Driven Updates**
To rigorously evaluate causality, four distinct intervention regimes are designed: ① **Unchanged** (baseline steering vectors); ② **Flip** (counterfactually setting the bias to $1 - b_v$, testing whether the downstream correlation slope exactly inverts); and ③ **Fully Biased DO/PD** (setting all verb biases uniformly to 0 or 1, testing if cross-verb variance is eliminated). Furthermore, to test whether steering vectors implement error-driven ICL adaptation, a signed prediction error variable is defined: $e = b_v - s \in (-1, 1)$, where $s=1$ for PD primes and $s=0$ for DO primes. By measuring the delta effect $\Delta\text{Pref} = \text{PrimedPref}_{\text{edited}} - \text{PrimedPref}_{\text{unchanged}}$, the setup tests whether reversing or saturating the error signal produces gradient-like updates proportional to the verb's baseline surprise.

### A Worked Example
Consider the prime verb *give*, which has a strong baseline preference for double object constructions ($b_v \approx 0.15$):
1. The model extracts steering vectors across 10 prompt sequences where *give* appears in a prepositional dative structure (e.g., *"A chef gave the soup to the customer"*), averaging hidden states at the verb position at layer 20 to yield $\bar{\theta}_{\langle\text{give}, \text{PD}\rangle}$.
2. The vector is mapped into the 50-dimensional PCA space and standardized; the Beta regression probe predicts $\hat{y}_i \approx 0.15$.
3. Under the **Flip** intervention, the counterfactual target is set to $y^*_i = 1 - 0.15 = 0.85$ (transforming it into a strongly PD-biased verb). The displacement vector $\Delta \tilde{z}_i$ is computed along the top 5 principal components.
4. The edited vector is inverted back to the 5,120-dimensional hidden state and added to the verb position of zero-shot target sentences (e.g., *"The professor showed..."*).
5. The downstream preference for PD sentences increases markedly, and across all 22 verbs, the regression slope between verb bias and primed preference inverts from positive ($+0.28$) to negative ($-0.27$), proving precise continuous causal control.

## Key Experimental Results

### Main Results
Experiments were conducted using Llama-2-13B across 22 ditransitive verbs and 23,100 synthetic sentence pairs. Table 1 reports the baseline structural priming effect (PE = PrimedPref - RawPref) induced by unedited steering vectors across different layers and context lengths ($n$):

| Context Length $n$ | Extraction Layer | PD-Primed PE [95% CI] | PD Correct Verbs (%) | DO-Primed PE [95% CI] | DO Correct Verbs (%) |
|---|---|---|---|---|---|
| $n=1$ | Layer 5 | -0.084 [-0.098, -0.071] | 9.1% | -0.098 [-0.111, -0.085] | 90.9% |
| $n=1$ | Layer 10 | -0.081 [-0.094, -0.069] | 9.1% | -0.114 [-0.126, -0.101] | 95.5% |
| $n=1$ | Layer 15 | -0.044 [-0.055, -0.033] | 27.3% | -0.152 [-0.165, -0.140] | 100.0% |
| $n=1$ | Layer 20 | -0.002 [-0.012, 0.009] | 54.5% | -0.176 [-0.188, -0.164] | 100.0% |
| $n=7$ | Layer 5 | -0.068 [-0.081, -0.056] | 22.7% | -0.095 [-0.108, -0.083] | 95.5% |
| $n=7$ | Layer 10 | -0.027 [-0.038, -0.016] | 31.8% | -0.105 [-0.116, -0.093] | 100.0% |
| $n=7$ | Layer 15 | +0.143 [+0.135, +0.151] | 100.0% | -0.172 [-0.184, -0.161] | 100.0% |
| $n=7$ | Layer 20 | +0.192 [+0.184, +0.200] | 100.0% | -0.248 [-0.261, -0.234] | 100.0% |
| $n=7$ | Layer 30 | +0.231 [+0.223, +0.239] | 100.0% | -0.257 [-0.270, -0.245] | 100.0% |
| $n=7$ | Layer 35 | +0.238 [+0.231, +0.246] | 100.0% | -0.263 [-0.276, -0.250] | 100.0% |

Expected structural priming emerges consistently from layer 15 onward, achieving 100% verb alignment for $n=7$.

### Ablation Study
Table 2 details the causal intervention results on verb bias, reporting fitted regression slopes and 95% confidence intervals across prime verbs for $n=1$:

| Prime Structure | Injection Layer | Unchanged Slope [95% CI] | Flipped Slope [95% CI] | DO-Edit Slope [95% CI] | PD-Edit Slope [95% CI] |
|---|---|---|---|---|---|
| PD Prime | Layer 5 | +0.272 [0.181, 0.396] | -0.126 [-0.194, -0.033] | -0.005 [-0.027, 0.014] | +0.059 [-0.086, 0.176] |
| PD Prime | Layer 15 | +0.275 [0.201, 0.357] | -0.201 [-0.255, -0.123] | -0.009 [-0.028, 0.012] | -0.010 [-0.115, 0.067] |
| PD Prime | Layer 20 | +0.278 [0.194, 0.377] | -0.273 [-0.344, -0.177] | +0.010 [-0.023, 0.055] | -0.028 [-0.128, 0.046] |
| PD Prime | Layer 30 | +0.260 [0.182, 0.343] | -0.514 [-0.624, -0.406] | -0.031 [-0.046, -0.008] | -0.041 [-0.082, -0.004] |
| DO Prime | Layer 5 | +0.263 [0.178, 0.382] | -0.130 [-0.201, -0.036] | -0.004 [-0.024, 0.013] | +0.060 [-0.088, 0.183] |
| DO Prime | Layer 15 | +0.210 [0.148, 0.274] | -0.178 [-0.223, -0.121] | +0.003 [-0.012, 0.017] | -0.010 [-0.112, 0.067] |
| DO Prime | Layer 20 | +0.160 [0.101, 0.226] | -0.233 [-0.304, -0.161] | +0.010 [-0.015, 0.043] | -0.065 [-0.181, 0.018] |
| DO Prime | Layer 30 | +0.103 [0.043, 0.163] | -0.470 [-0.623, -0.340] | -0.017 [-0.032, 0.001] | -0.116 [-0.199, -0.047] |

Diagnostic leave-one-verb-out (LOVO) probing confirms:
- Static PD bias Spearman rank correlation exceeds 0.80 by layer 10 and remains stable through layer 40;
- Prime structure binary classification reaches near 100% accuracy as early as layer 5;
- Signed error signal correlation peaks at 0.91 in middle layers (layers 17–23).

### Key Findings
- **Symmetric Causal Reversal**: Counterfactually flipping the verb bias systematically flips the downstream priming slope from positive to negative across all tested layers, while saturated edits (DO-edit and PD-edit) collapse the slope to near-zero, demonstrating that the identified direction causally governs verb bias.
- **Layerwise Dissociation**: Causal manipulability of verb bias emerges as early as layer 5, well before steering vectors reliably trigger structural priming (layer 15). This indicates that lexical prior bias is encoded in early layers, but its functional integration with syntactic context to influence generation occurs deeper in the network.
- **Absence of the Inverse Frequency Effect (IFE)**: In the unchanged condition, steering vectors exhibit a positive slope (higher PD bias induces larger PD preference shift), directly contradicting the negative slope predicted by the IFE in human priming and online ICL. Thus, additive steering mimics **transient activation** rather than the full **implicit error-driven learning** mechanism.

## Highlights & Insights
- Extends causal representation interventions from discrete binary properties to genuine continuous variables using a regularized PCA-normalization-regression pipeline that supports precise counterfactual target values.
- Uncovers a critical conceptual limitation of additive steering vectors: although prediction error information is measurably present (probe correlation of 0.91) and causally responsive under explicit intervention, additive vectors alone fail to naturally execute error-driven adaptation during standard generation.
- Formulates a clear mapping between psycholinguistic models (transient activation vs. implicit learning) and LLM computational mechanisms (additive activation steering vs. weight-level/low-rank updates).

## Limitations & Future Work
- **Token Extraction Position**: Steering vectors were extracted exclusively at the verb token. Critical disambiguation information in dative structures often appears after the first noun phrase (the presence of *to*) or at the end of the sentence; extracting multi-position or sequence-final vectors may capture additional error dynamics.
- **Linearity Assumptions**: The intervention relies on PCA projection and linear regression, which might fail to capture nonlinearly encoded continuous variables.
- **Dominance of Binary Prime Structure**: The signed error variable is partly correlated with the binary prime structure; future work should explore richer, multi-factorial continuous psycholinguistic variables.

## Related Work & Insights
- **vs LEACE (Belrose et al., 2023) & INLP (Ravfogel et al., 2020)**: LEACE and INLP perform concept erasure to prove feature necessity, whereas this approach edits continuous representations to specific scalar values to test directional sufficiency and causal control.
- **vs Function / Task Vectors (Todd et al., 2024; Hendel et al., 2023)**: Prior work validated task vectors for discrete in-context tasks (such as antonyms or capitalized forms); this study expands task vectors into graded continuous psycholinguistic phenomena and exposes their limits in error-driven ICL.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the first formal methodology for causal intervention on continuous variables in LLMs with elegant validation in psycholinguistic priming.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous LOVO probing, cross-layer tracking, confidence intervals across 22 verbs and 23,100 examples, and multiple intervention regimes.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid mathematical grounding, clear conceptual figures, and disciplined distinction between representation and causal deployment.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational tool for continuous interpretability and deepens theoretical understanding of the boundary between steering vectors and in-context learning.

---
title: >-
  [Paper Note] On Objective Mismatch in Molecular Retrieval from Tandem Mass Spectrometry
description: >-
  [NeurIPS 2026][Computational Biology][tandem mass spectrometry] Investigating objective mismatch between molecular fingerprint prediction and downstream retrieval through Bayes-risk analysis, proving tight regret bounds governed by candidate similarity bands and aleatoric uncertainty.
tags:
  - NeurIPS 2026
  - "Computational Biology"
  - tandem mass spectrometry
  - molecular retrieval
  - molecular fingerprints
date: 2026-12-01
content_hash: 2602165070000000
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/computational_biology/on_objective_mismatch_in_molecular_retrieval_from_tandem_mass_spectrometry/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/computational_biology/on_objective_mismatch_in_molecular_retrieval_from_tandem_mass_spectrometry/) for clean math rendering, diagrams, and cross-venue search.

# On Objective Mismatch in Molecular Retrieval from Tandem Mass Spectrometry

**Conference**: NeurIPS 2026  
**arXiv**: [2602.16507](https://arxiv.org/abs/2602.16507)  
**Code**: [https://github.com/gdewael/ms-mole](https://github.com/gdewael/ms-mole)  
**Area**: Computational Biology  
**Keywords**: tandem mass spectrometry, molecular retrieval, molecular fingerprints, objective mismatch, Bayes-risk and regret bounds  
**Web**: [https://en.papernotes.org/NeurIPS2026/computational_biology/on_objective_mismatch_in_molecular_retrieval_from_tandem_mass_spectrometry/](https://en.papernotes.org/NeurIPS2026/computational_biology/on_objective_mismatch_in_molecular_retrieval_from_tandem_mass_spectrometry/)  

## TL;DR
This paper investigates the objective mismatch between fingerprint prediction accuracy and downstream candidate retrieval (HR@k) in tandem mass spectrometry from a decision-theoretic perspective, deriving tight regret bounds driven by candidate similarity bands and aleatoric uncertainty, and demonstrating an inherent Pareto trade-off.

## Background & Motivation
Liquid chromatography-tandem mass spectrometry (LC-MS/MS) is the standard analytical tool for identifying small molecules and metabolites in biological samples. In computational mass spectrometry, a predominant paradigm for molecular structure identification is fingerprint-based retrieval: a neural network predicts a high-dimensional, sparse binary substructure vector (the molecular fingerprint) from the fragmentation spectrum, which is subsequently scored and ranked against candidate molecular structures in reference databases via similarity functions such as Tanimoto (IoU) or cosine similarity. For years, the community has operated under the implicit assumption that more accurate fingerprint predictions naturally lead to superior downstream retrieval performance, leading practitioners to optimize bitwise classification losses or vectorwise similarity objectives.

However, fragmentation behaviors are governed by intricate physical chemistry, and due to incomplete information and spectral ambiguity, a given mass spectrum frequently cannot be deterministically mapped to a single compound, giving rise to substantial aleatoric uncertainty. Simultaneously, chemical space is vast and candidate databases are densely populated with structural isomers and near-identical analogs. Existing literature lacks a formal decision-theoretic understanding of the alignment between training loss functions and downstream retrieval metrics. When a model maximizes expected fingerprint similarity under uncertainty, the Bayes-optimal prediction often fails to be the most discriminative decision for ranking candidates, frequently resulting in severe retrieval degradation.

To resolve this persistent tension between fingerprint accuracy and retrieval success, the authors adopt a statistical decision-theoretic framework to systematically compare their Bayes-optimal decision rules. **Core idea: formulate molecular retrieval through statistical decision theory and derive tight regret bounds governed by the candidate similarity band $(\sigma_{\max} - \sigma_{\min})$ and conditional aleatoric uncertainty $(1 - p_\star)$, establishing both theoretically and empirically that fingerprint similarity and retrieval hit rate form an intrinsic Pareto frontier.**

## Method

### Overall Architecture
The molecular retrieval pipeline consists of two primary operational phases: first, an input tandem mass spectrum $x$ is embedded by a spectrum embedder $E(x)$ (implemented as either a multi-layer perceptron on binned spectra or a Transformer encoder operating on peak tokens) and projected to produce a soft molecular fingerprint prediction $\hat{y} \in [0, 1]^m$; second, this prediction is matched against candidate fingerprints in a query-specific candidate pool $\mathcal{C} = \{c_1, \dots, c_l\}$ via matching scores $s_j = \text{sim}(c_j, \hat{y})$ to rank the candidates.

The theoretical and empirical analysis inspects three primary categories of training loss functions and their induced Bayes-optimal decision rules: (1) bitwise losses (such as Binary Cross-Entropy and Focal Loss) that decouple the label vector into independent bit classifications to target Hamming accuracy; (2) vectorwise losses (such as soft Cosine Loss and soft IoU/Tanimoto Loss) that optimize the global continuous prediction vector against the target; and (3) listwise contrastive losses that frame retrieval as a multi-class classification problem under local candidate negative sampling, acting as smooth surrogates for Top-1 retrieval hit rate.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input mass spectrometry peak data x<br/>binned vectors or peak tokens"] --> B["Spectral embedding & fingerprint prediction<br/>MLP or Transformer architecture"]
    B --> C["Training across three loss families<br/>bitwise / vectorwise / listwise contrastive"]
    C --> D["Bayes-optimal decision rule derivation<br/>revealing divergence of HR@1 / Cosine / IoU / Bit"]
    D --> E["Candidate similarity band & regret bounds<br/>governed by uncertainty & similarity span"]
    E --> F["Downstream candidate database reranking<br/>manifesting Pareto front between Tanimoto & HR@k"]
```

### Key Designs

**1. Bayes-optimal decision rules and closed-form solutions: formalizing decision divergences under uncertainty**

Under the standard closed-world assumption where the true ground-truth molecule exists within the candidate set $\mathcal{C}=\{c_1, \dots, c_l\}$, the conditional posterior distribution over candidates is $p(c_j \mid x)$. For any target utility metric $U(\hat{y}, y)$, the Bayes-optimal decision rule selects the prediction maximizing expected utility: $y_U^\star(x) = \arg\max_{\hat{y}} \sum_{j=1}^l U(\hat{y}, c_j) p(c_j \mid x)$. The analysis reveals that:
- For retrieval Hit Rate @ 1 (HR@1), where utility is the indicator $\mathbb{I}[y = \hat{y}]$, the Bayes-optimal decision corresponds precisely to the Maximum A Posteriori (MAP) estimate: $y_{\text{HR}@1}^\star(x) = \arg\max_{c \in \mathcal{C}} p(c \mid x)$.
- For bitwise accuracy, the Bayes-optimal decision chooses bitwise marginal modes $y_i^\star = \arg\max_{b \in \{0, 1\}} \mathbb{P}(Y_i=b \mid x)$, completely ignoring label dependencies.
- For cosine similarity over binary predictions, the authors derive a novel closed-form solution: one computes bit weights $w_i = \sum_y \frac{y_i p(y \mid x)}{\|y\|_2}$ and sorts them in descending order $w_{(1)} \ge \dots \ge w_{(m)}$; the optimal support set always consists of the top-$s^\star$ indices, where the optimal sparsity level $s^\star$ maximizes a one-dimensional objective:
$$s^\star \in \arg\max_{s \in \{1, \dots, m\}} \frac{1}{\sqrt{s}} \sum_{t=1}^s w_{(t)}$$
This closed-form formulation demonstrates that even on toy distribution examples, $y_{\text{HR}@1}^\star$, $y_{\text{BIT}}^\star$, $y_{\text{COS}}^\star$, and $y_{\text{Tan}}^\star$ diverge into distinct, non-overlapping binary vectors.

**2. Candidate similarity bands and tight regret bounds: quantifying performance degradation**

To quantify the expected penalty when decoding with decision rule $V$ while evaluating under metric $U$, the authors define the conditional regret $\mathcal{R}_U^{\text{vs } V} := \mathbb{E}[U(Y, y_U^\star(x)) \mid x] - \mathbb{E}[U(Y, y_V^\star(x)) \mid x]$. Let the candidate similarity band be defined by $\sigma_{\min} := \min_{i \neq j} U_{\text{sim}}(c_i, c_j)$ and $\sigma_{\max} := \max_{i \neq j} U_{\text{sim}}(c_i, c_j)$, with maximum posterior probability $p_\star = \max_j p(c_j \mid x)$. The authors prove two tight regret bounds:
- **Regret of HR@1 evaluated under vectorwise similarity**: for any symmetric similarity metric (e.g., Tanimoto or Cosine), decoding via the HR@1 MAP estimate incurs regret bounded by:
$$\mathcal{R}_{\text{sim}}^{\text{vs HR@1}} \le \left[(\sigma_{\max} - \sigma_{\min})(1 - p_\star - p_{\text{sim}}) - (1 - \sigma_{\max})(p_\star - p_{\text{sim}})\right]_+$$
which is mathematically proven to be tight under worst-case candidate configurations.
- **Regret of vectorwise similarity evaluated under HR@1**: when decoding via similarity-optimal predictions, the regret in HR@1 retrieval satisfies:
$$\mathcal{R}_{\text{HR}@1}^{\text{vs sim}} \le \min\left\{p_\star, \frac{\sigma_{\max} - \sigma_{\min}}{1 - \sigma_{\max}} (1 - p_\star)\right\}$$
These theorems isolate two fundamental drivers of regret: conditional aleatoric uncertainty $(1 - p_\star)$ (which inflates when spectra are ambiguous and posteriors flatten) and the width of the candidate similarity band $(\sigma_{\max} - \sigma_{\min})$. When candidate sets contain near-duplicate fingerprints ($\sigma_{\max} \to 1$), the denominator shrinks, drastically widening the regret. The authors also establish a sufficient condition for decision agreement: $\Delta \ge \frac{\sigma_{\max}-\sigma_{\min}}{1-\sigma_{\max}} (1 - p_\star)$, where $\Delta$ is the margin between the top two posterior candidates.

**3. Contrastive loss as an HR@1 surrogate and finite-sample decomposition: bridging theory to practice**

The authors establish a formal theoretical link demonstrating why listwise contrastive learning acts as a smooth surrogate for HR@1 retrieval. In learning-to-rank literature (e.g., ListNet), the top-1 probability of candidate $a$ given matching scores $\mathcal{S}$ is $P_{\mathcal{S}}(a) = \frac{\exp(s_a)}{\sum_j \exp(s_j)}$. Minimizing the cross-entropy of this distribution with the true positive candidate yields the contrastive loss function. Since computing categorical cross-entropy over all $2^m$ possible molecular structures is intractable, the candidate set $\mathcal{C}$ provides an effective, deterministic negative sampling mechanism. Furthermore, an exact algebraic regret decomposition:
$$\mathcal{R}_U(\pi) = \mathbb{E}_X\left[\mathcal{R}_U^{\text{vs } V}(X)\right] + \mathbb{E}_X\left[\Delta_U^{(V)}(\pi \mid X)\right]$$
cleanly partitions the empirical regret of a trained neural predictor into an intrinsic Bayes-level objective mismatch term and a statistical generalization error term that contracts as sample size $n$ increases.

### Loss & Training
The study benchmarks eight loss functions: BCE, Focal Loss (with $\gamma \in \{1, 2, 5, 10\}$), Cosine Loss, IoU/Tanimoto Loss, and four contrastive variants. Contrastive matching functions $g(x, c_j)$ are categorized into: $g_{\text{Fp-Cos}}$ (cosine similarity between predicted and candidate fingerprints), $g_{\text{Emb-Cos}}$ (cosine similarity between projected spectral embeddings and candidate embeddings), $g_{\text{Fp-MLP}}$ (a 3-layer MLP over concatenated fingerprint features), and $g_{\text{Emb-MLP}}$. Models are optimized with Adam on a single A100 GPU for up to 50 epochs on MassSpecGym (20 epochs on Enveda-180) with batch size 64. Learning rates and contrastive temperatures $\tau$ are tuned via validation HR@20 grid search.

## Key Experimental Results

### Main Results
Systematic evaluations were performed on MassSpecGym (under both equal-mass and equal-formula candidate pools) and Enveda-180 using both MLP and Transformer architectures. The table below presents test performance for Transformer models across different loss functions (mean $\pm$ standard deviation across 5 independent runs):

| Loss Function Family | MassSpecGym (Equal-Mass) HR@1 (%) | MassSpecGym (Equal-Mass) HR@20 (%) | MassSpecGym Tanimoto Similarity | Enveda-180 (Equal-Mass) HR@1 (%) | Enveda-180 Tanimoto Similarity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| BCE (Bitwise) | $15.47 \pm 0.28$ | $50.02 \pm 0.24$ | $21.07 \pm 0.25$ | $53.01 \pm 0.33$ | $32.49 \pm 0.06$ |
| Focal Loss (Bitwise, $\gamma=2$) | $17.03 \pm 0.37$ | $51.87 \pm 0.50$ | $21.27 \pm 0.13$ | $57.30 \pm 0.09$ | $31.93 \pm 0.08$ |
| Cosine Loss (Vectorwise) | $14.31 \pm 0.52$ | $51.14 \pm 0.16$ | $21.92 \pm 0.17$ | $50.88 \pm 0.03$ | $33.26 \pm 0.07$ |
| IoU Loss (Vectorwise) | $09.43 \pm 0.50$ | $38.80 \pm 0.43$ | $\mathbf{22.13 \pm 0.15}$ | $43.14 \pm 0.01$ | $\mathbf{34.38 \pm 0.04}$ |
| Contr. Fp-Cos (Listwise) | $\mathbf{18.50 \pm 0.38}$ | $\mathbf{58.62 \pm 0.27}$ | $08.13 \pm 0.67$ | $\mathbf{63.11 \pm 0.05}$ | $04.64 \pm 0.05$ |
| Contr. Emb-Cos (Listwise) | $16.13 \pm 0.69$ | $53.73 \pm 1.41$ | N/A | $63.05 \pm 0.02$ | N/A |
| Contr. Emb-MLP (Listwise) | $16.96 \pm 0.72$ | $55.05 \pm 1.47$ | N/A | $61.90 \pm 0.21$ | N/A |
| JESTR Baseline [13] | 15.13 | 60.32 | - | - | - |

### Ablation Study: Impact of Fingerprint Targets on Similarity Bands and Retrieval
The authors applied the similarity band metric $(\sigma_{\max} - \sigma_{\min})$ to guide fingerprint selection, comparing Morgan fingerprints across varying radii alongside RDKit and MAP4 fingerprints on MassSpecGym:

| Fingerprint Representation | IoU Train Tanimoto Similarity | IoU Train HR@1 (%) | Contr. Fp-Cos HR@1 (%) | Retrieval Gap (Contr. - IoU) | Median Band $(\sigma_{\max} - \sigma_{\min})$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Morgan ($r=2$, Default) | $22.13 \pm 0.15$ | $09.43 \pm 0.50$ | $\mathbf{18.50 \pm 0.38}$ | $+9.07$ | 0.342 |
| Morgan ($r=4$) | $15.64 \pm 0.16$ | $09.27 \pm 0.30$ | $11.90 \pm 1.28$ | $+2.63$ | 0.223 |
| Morgan ($r=8$) | $12.88 \pm 0.07$ | $08.17 \pm 0.49$ | $09.65 \pm 0.91$ | $+1.48$ | 0.187 |
| RDKit | $\mathbf{34.89 \pm 0.14}$ | $09.51 \pm 0.20$ | $13.38 \pm 0.59$ | $+3.87$ | 0.471 |
| MAP4 | $21.09 \pm 0.17$ | $\mathbf{11.79 \pm 0.25}$ | $18.14 \pm 0.62$ | $\mathbf{+6.35}$ | $\mathbf{0.173}$ |

### Key Findings
- **Emergence of a Pareto Front**: The IoU loss achieves the highest fingerprint accuracy (Tanimoto 22.13 on MassSpecGym) but suffers from poor retrieval (HR@1 of only 9.43%). Conversely, contrastive learning (Contr. Fp-Cos) attains the best retrieval (HR@1 18.50%) while its binarized fingerprint prediction exhibits collapsed Tanimoto similarity (8.13%). The two objectives form an explicit Pareto frontier, verifying that the most accurate fingerprint predictor is not the most discriminative retriever.
- **Empirical Validation of Similarity Bands**: Partitioning the MassSpecGym test set by candidate similarity bandwidth confirms that wider bands ($\sigma_{\max} - \sigma_{\min} = 0.67$) produce a significantly larger HR@1 retrieval gap between contrastive and IoU models ($7.15\%$) compared to narrow-band sets ($5.63\%$ at band $0.21$), directly supporting Theorem 3.3.
- **MAP4 as a Superior Representation**: While increasing the Morgan radius narrows the similarity band, it severely degrades target predictability (Tanimoto drops from 22.13 to 12.88), inflating $(1 - p_\star)$. MAP4 uniquely balances both requirements, maintaining high predictability (21.09) with a much narrower similarity band (0.173), resulting in reduced regret and superior retrieval-accuracy trade-offs.

## Highlights & Insights
- Formulates the persistent debate between fingerprint accuracy and molecular retrieval within a rigorous decision-theoretic framework, providing the first closed-form Bayes-optimal rule for cosine similarity in multi-label prediction.
- Derives tight, bidirectional regret bounds that explicitly incorporate offline-computable candidate similarity statistics $(\sigma_{\max} - \sigma_{\min})$, revealing how structural isomer density directly inflates retrieval degradation under similarity objectives.
- Establishes a principled paradigm for molecular fingerprint design: effective representations must simultaneously offer high target predictability (low aleatoric uncertainty) and narrow candidate similarity bands (high structural discrimination), demonstrating the empirical superiority of MAP4 over conventional Morgan fingerprints.

## Limitations & Future Work
- **Closed-World Assumption**: The theoretical formulations assume the ground-truth compound resides within the candidate database ($y \in \mathcal{C}$); extending regret bounds to open-set unannotated metabolomics (the "chemical dark matter") remains unaddressed.
- **Focus on Top-1 Retrieval**: While the appendix outlines connections to top-$k$ calibration, the tight bidirectional regret bounds are derived specifically for HR@1.
- **Multi-Objective Loss Optimization**: Although hybrid weighting of contrastive and IoU losses shows promising transitional dynamics on the Pareto front, adaptive methods to dynamically balance de novo conditioning representations with retrieval discrimination remain open for exploration.

## Related Work & Insights
- **vs CSI:FingerID [5]**: CSI:FingerID uses independent SVMs optimizing bitwise accuracy; this work formally proves that bitwise objectives exhibit worst-case regret of at least $1/2$ against vectorwise similarity and retrieval metrics.
- **vs MIST [12]**: MIST employs a two-stage training scheme (cosine pretraining followed by contrastive fine-tuning); this paper provides the theoretical underpinning for why cosine-pretrained representations collapse in retrieval and why contrastive tuning directly targets the HR@1 surrogate.
- **vs JESTR [13] / CMSSP [14]**: Pure contrastive embedding methods discard interpretable fingerprint outputs entirely; this study demonstrates that pairing contrastive objectives with low-regret fingerprints like MAP4 preserves physical interpretability while achieving competitive retrieval accuracy.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First study to apply Bayes-risk analysis and tight regret bounds to tandem mass spectrometry retrieval, deriving the cosine closed-form solution and similarity band theory.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates two major benchmarks, eight loss formulations, MLP and Transformer backbones, and five molecular fingerprint targets with extensive statistical validation.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical developments paired with clear biochemical intuition and compelling empirical progression.
- Value: ⭐⭐⭐⭐⭐ Delivers fundamental theoretical clarity and practical loss-selection guidelines for computational metabolomics and structured molecular retrieval.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] On the Design Space of Discrete Diffusion Online Adaptation for Molecular Optimization](https://en.papernotes.org/NeurIPS2026/others/on_the_design_space_of_discrete_diffusion_online_adaptation_for_molecular_o/)
- [\[NeurIPS 2026\] PMO-Dock: Benchmarking Docking, Specificity, and Generalization in Molecular Optimization](https://en.papernotes.org/NeurIPS2026/computational_biology/pmo-dock_benchmarking_docking_specificity_and_generalization_in_molecular_optimi/)
- [\[NeurIPS 2026\] MoMHa: Multi-Objective Optimization of LLM Harnesses over Accuracy, Safety, and Tokens](https://en.papernotes.org/NeurIPS2026/others/momha_multi-objective_optimization_of_llm_harnesses_over_accuracy_safety_and_tok/)
- [\[NeurIPS 2026\] Retrieval Heads Meet Vision: Uncovering How VLMs Locate and Extract Visual Information](../interpretability/retrieval_heads_meet_vision_uncovering_how_vlms_locate_and_extract_visual_inform.md)
- [\[NeurIPS 2026\] WebNavigator: Global Web Navigation via Interaction Graph Retrieval](https://en.papernotes.org/NeurIPS2026/llm_agent/webnavigator_global_web_navigation_via_interaction_graph_retrieval/)

</div>

<!-- RELATED:END -->

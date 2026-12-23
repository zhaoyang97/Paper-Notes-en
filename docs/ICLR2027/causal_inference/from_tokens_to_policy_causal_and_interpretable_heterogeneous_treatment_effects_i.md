---
title: >-
  [Paper Note] From Tokens to Policy: Causal and Interpretable Heterogeneous Treatment Effects Identification
description: >-
  [ICLR 2027][Causal Inference][Heterogeneous Treatment Effects] Formulates causal and interpretable HTE identification as Markov-blanket discovery over sparse foundation-model dictionaries via NEXIS, achieving exact recovery guarantees and uncovering environmental modifiers in two African anti-poverty programs.
tags:
  - ICLR 2027
  - Causal Inference
  - Heterogeneous Treatment Effects
  - Markov Blanket Discovery
  - Sparse Autoencoders
date: 2026-12-19
content_hash: d3b6ab3a1a485e6b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/causal_inference/from_tokens_to_policy_causal_and_interpretable_heterogeneous_treatment_effects_i/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/causal_inference/from_tokens_to_policy_causal_and_interpretable_heterogeneous_treatment_effects_i/) for clean math rendering, diagrams, and cross-venue search.

# From Tokens to Policy: Causal and Interpretable Heterogeneous Treatment Effects Identification

**Conference**: ICLR 2027  
**arXiv**: [2606.17010](https://arxiv.org/abs/2606.17010)  
**OpenReview**: [https://openreview.net/forum?id=rO8xykiPQP](https://openreview.net/forum?id=rO8xykiPQP)  
**Paper**: [Project Page](https://www.riccardocadei.com/NEXIS/)  
**Area**: Causal Inference  
**Keywords**: Heterogeneous Treatment Effects, Causal Identification, Markov Blanket Discovery, Sparse Autoencoders, Policy Optimization  
**Web**: [https://en.papernotes.org/ICLR2027/causal_inference/from_tokens_to_policy_causal_and_interpretable_heterogeneous_treatment_effects_i/](https://en.papernotes.org/ICLR2027/causal_inference/from_tokens_to_policy_causal_and_interpretable_heterogeneous_treatment_effects_i/)  

## TL;DR
This paper reframes causal and human-interpretable Heterogeneous Treatment Effect (HTE) identification as a Markov-blanket discovery problem over sparse foundation-model representations, introducing NEXIS—an iterative conditional testing algorithm with asymptotic exact-recovery guarantees that strips away spurious proxies on semi-synthetic CelebA benchmarks and surfaces environmental modifiers in two African anti-poverty evaluations.

## Background & Motivation
Real-world policy interventions rarely affect all units uniformly, making the identification of what drives treatment effect heterogeneity central to principled policy adaptation. Existing HTE estimators, however, remain trapped in a trade-off between expressivity and interpretability. Flexible estimators such as causal forests, meta-learners, and deep representation models can accurately predict pointwise Conditional Average Treatment Effects (CATE)—even from unstructured modalities—yet they operate as black boxes that do not expose the underlying drivers. Conversely, interpretable approaches such as causal trees and causal rule ensembles operate over small, hand-curated sets of structured covariates that are costly to collect, prone to omitting latent environmental or socioeconomic factors, and incapable of separating true causal interactors from in-distribution correlates.

A deeper structural obstacle lies in the distinction between effect modification and causal interaction. Under the graphical taxonomy of VanderWeele and Robins, only direct effect modifiers—variables that genuinely interact with the treatment—constitute a minimal, causally actionable characterization of heterogeneity. Indirect upstream modifiers, downstream proxies, and common-cause companions all exhibit genuine subgroup variation in observational data, yet intervening on them yields misleading or null policy gains (for instance, road density visible in satellite imagery may co-vary with local market presence as a common-cause modifier, so building roads where no market exists fails to amplify a cash-transfer program). Although multimodal pre-treatment measurements (such as satellite imagery) paired with foundation models and sparse autoencoders (SAEs) make it plausible to capture latent direct modifiers in a high-dimensional dictionary, learned representations remain partially entangled. As a result, almost every dictionary coordinate inherits marginal heterogeneity, giving rise to what the authors call the Experimental Power Paradox: as sample size or effect magnitude grows, standard marginal screening converges to the entire set of marginal modifiers rather than the direct interactors, causing precision to collapse.

To break this structural failure, the paper shifts from marginal screening to conditional Markov-blanket discovery, exploiting the fact that direct modifiers d-separate all other pre-treatment variables from the treatment effect. **Core idea: map complex pre-treatment observations into a Principally Aligned sparse dictionary via a pretrained foundation model and TopK SAE, then apply Neural EXposure Interaction Search (NEXIS)—a forward conditional CATE-equivalence search with a spectral-gap gate followed by terminal all-subset backward certification—to recover the unique mean Markov boundary of the CATE with asymptotic probability at least $1-\alpha$, before labeling retained atoms post-hoc with a vision-language model (VLM) for policy design.**

## Method

### Overall Architecture
Given a randomized experiment (or a quasi-experiment satisfying conditional parallel trends) with multimodal pre-treatment measurements, binary treatment assignment, and observed outcomes, NEXIS aims to recover the minimal sufficient set of dictionary coordinates corresponding to the latent direct effect modifiers without ever observing those latent factors directly. The end-to-end pipeline proceeds in four stages: first, raw unstructured observations are encoded through a frozen foundation model and a TopK sparse autoencoder trained on an independent corpus, then concatenated with structured covariates and spectral indices; second, forward conditional search iteratively admits the candidate coordinate carrying the strongest residual CATE heterogeneity subject to Bonferroni and spectral-gap gates; third, terminal backward certification tests each admitted candidate against every subset of the remaining candidates at a uniform threshold to eliminate redundant proxies without post-selection bias; finally, completely decoupled from statistical inference, retained neural atoms are interpreted post-hoc by prompting a VLM to contrast their top- and bottom-activating inputs.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Pre-Treatment Data + Structured Covariates"] --> B["Principally Aligned Dictionary & Markov-Blanket Formulation<br/>Foundation Model + TopK SAE Candidate Pool"]
    B --> C["Forward Conditional CATE-Equivalence Search & Spectral-Gap Gate<br/>Iteratively Admit Strongest Residual Interactor"]
    C -->|No candidate passes Bonferroni & spectral-gap gates| D["Terminal All-Subset Backward Certification<br/>Filter Redundant Proxies at Uniform α/m"]
    D --> E["Post-Hoc VLM Interpretation & Quasi-Experimental Extension<br/>Contrast Top/Bottom Tiles for Policy Hypotheses"]
```

### Key Designs

**1. Principally Aligned Dictionary & Markov-Blanket Formulation: reducing latent interaction discovery to observed-space boundary search**

Because direct effect modifiers are typically unobserved in raw surveys and entangled inside high-dimensional modalities, the paper formalizes three structural assumptions bridging the latent causal target and the learned representation. Measurement Sufficiency requires the aggregated pre-treatment measurements to retain all heterogeneity information about the treatment effect, while Representation Sufficiency ensures the learned dictionary preserves that information. The pivotal condition is Principal Alignment: rather than demanding strict monosemanticity, it requires an injective map assigning each latent direct modifier to a single principal proxy coordinate in the dictionary that screens off the modifier from all remaining dictionary coordinates.

Combined with faithfulness (composition of coordinate-wise conditional independences and local mean-adjacency faithfulness), Lemma A.1 establishes that the set of principal proxy coordinates $\mathcal{S}^\star$ forms the unique mean Markov boundary of the CATE over the dictionary. Consequently, once $\mathcal{S}^\star$ is conditioned on, every non-principal coordinate—whether an indirect modifier, a proxy, or an entangled SAE companion—carries zero residual CATE signal, whereas omitting any coordinate in $\mathcal{S}^\star$ alters the conditional CATE. This reformulation turns latent causal interaction identification into a well-posed conditional mean-independence search over observed dictionary coordinates.

**2. Forward Conditional CATE-Equivalence Search & Spectral-Gap Gate: overcoming the experimental power paradox under residual entanglement**

Marginal screening fails structurally because correlated companions of a strong direct modifier remain marginally significant and proliferate as statistical power increases. NEXIS instead grows a candidate set $S$ sequentially by testing, for every remaining coordinate $j \notin S$, the conditional CATE-equivalence null hypothesis

$$
H_0(j \mid S): \mathbb{E}[\tau \mid \bm{Z}^{S \cup \{j\}}] = \mathbb{E}[\tau \mid \bm{Z}^S] \quad \text{a.s.}
$$

At each round, the algorithm selects the candidate with the smallest $p$-value and admits it only if it passes a Bonferroni gate ($p_{j^\star}(S) \le \alpha / |\bar{S}|$, with Benjamini–Hochberg FDR as a drop-in alternative for larger truth sets). The conditional test itself is modular across three parametric-to-nonparametric families: the default linear treatment-interaction $t$-test fits OLS on treatment, current selections, candidate, and their interactions without cross-fitting, maximizing finite-sample power when conditional CATEs are near-linear; the doubly-robust Generalized Covariance Measure (GCM) uses R-learner pseudo-outcomes with quadratic or LightGBM nuisances for nonlinear but monotone heterogeneity; and the sample-split Projected Covariance Measure (PCM) learns a projection of the conditional-mean contrast on half the data to detect non-monotone (e.g., U-shaped) heterogeneity where linear tests and GCM are blind.

Because real SAE dictionaries satisfy Principal Alignment only approximately, tiny residual leakage on correlated companions can still yield significant conditional $p$-values at large sample sizes. To guard against this finite-resolution misalignment, the practical default adds a spectral-gap gate when $S \neq \emptyset$: a new candidate is admitted only if the magnitude of its conditional test statistic is at least $\rho$ times that of the weakest previously admitted coordinate (default $\rho=0.5$). This filters out weak entangled companions whose standardized conditional signal trails genuine principal modifiers.

**3. Terminal All-Subset Backward Certification: avoiding post-selection inference with an exact-recovery guarantee**

Forward selection alone cannot guarantee precision: a coordinate mixing signals from multiple direct modifiers may enter early and only become redundant once all true principal proxies are admitted. Pruning only against the data-selected complement $S \setminus \{j\}$—as in Inter-IAMB—creates a post-selection inference problem because the conditioning set is random, invalidating standard fixed-set $p$-value guarantees.

NEXIS resolves this cleanly via terminal all-subset backward certification. Once forward search halts at $\widetilde{S}$, each candidate $j \in \widetilde{S}$ is retained only if $\max_{A \subseteq \widetilde{S}\setminus\{j\}} p_j(A) \le \alpha/m$ across every subset $A$ of the other candidates (evaluated lazily from largest to smallest, with all removals executed simultaneously). Under Theorem 4.1, on the high-probability event that forward search recalls $\mathcal{S}^\star$, any false coordinate $j' \notin \mathcal{S}^\star$ must be tested at the fixed, non-random ground-truth conditioning set $A = \mathcal{S}^\star$. Fixed-set test validity applies directly at $\mathcal{S}^\star$, and a simple union bound over the at most $m - |\mathcal{S}^\star|$ non-principal coordinates bounds the asymptotic false-discovery probability by $\alpha$ without paying a multiplicity penalty for the exponential number of subsets, yielding $\liminf_n \mathbb{P}(\widehat{\mathcal{S}}_n = \mathcal{S}^\star) \ge 1 - \alpha$. Because causal mechanisms are sparse, $|\widetilde{S}|$ stays tiny in practice (median 2, maximum 7 across 6,300 CelebA runs), keeping the at-most $|\widetilde{S}|2^{|\widetilde{S}|-1}$ terminal tests inexpensive.

**4. Post-Hoc VLM Interpretation & Quasi-Experimental Extension: closing the loop from pixels to policy hypotheses**

To prevent human confirmation bias and avoid leaking semantic labels into statistical inference, NEXIS runs entirely on anonymous dictionary indices. Only after backward certification finishes are the top-12 and bottom-12 activating satellite tiles for each retained neuron presented side by side to Qwen2.5-VL-72B-Instruct to produce a concise landscape description and confidence score. This surfaces previously unmeasured environmental modifiers without pre-specifying concepts.

The authors also extend NEXIS beyond pure RCTs to quasi-experimental settings such as Ghana's LEAP 1000 regression-discontinuity difference-in-differences (RDD-DiD) design. By applying NEXIS to first-differenced outcomes $\Delta Y = Y_{\mathrm{post}} - Y_{\mathrm{pre}}$ under local as-if-randomization near the eligibility cutoff and a subset-wise covariate-adjusted parallel trends condition—requiring $\Delta Y(0)$ to be mean-independent of treatment given $\bm{Z}^A$ for every fixed subset $A$—both the exact-recovery guarantee and the local interventional CATE identification carry over directly to the marginal eligible population.

### A Worked Example
In the Ghana LEAP 1000 evaluation (2,331 households across 162 communities; 1,185 treated, 1,146 comparison; DiD local ATT $+7.35$ GH¢/month in adult-equivalent expenditure), 2015 baseline Landsat-8 composites at 30 m resolution are embedded via a frozen Prithvi-EO geospatial foundation model into 768-dimensional community vectors. A TopK SAE ($4{,}096$ hidden units, $k=25$) is trained on a held-out Ghana national satellite grid; filtering out neurons active in fewer than 5 LEAP communities leaves 131 active atoms, which are pooled with 12 spectral indices and 24 household survey covariates ($m=167$ candidates).

While an uncorrected marginal screen with community-clustered standard errors flags 18 coordinates (17 SAE atoms and 1 survey covariate), running NEXIS ($\alpha=0.05$, $\rho=0.5$, linear test, terminal threshold $\alpha/m \approx 3.0\times 10^{-4}$) selects and certifies exactly 2 satellite neurons and zero survey covariates or spectral indices. Post-hoc VLM inspection labels them as **ephemeral waterways** (active in 6 communities; GATE $+42.9$ vs. $+6.0$ GH¢/month, certification $p=3.2\times 10^{-8}$) and **closed-canopy forest** (active in 5 communities; GATE $+56.2$ vs. $+6.4$ GH¢/month, certification $p=2.0\times 10^{-5}$), reflecting impacts 6–8$\times$ the overall average. Comparing 2015 and 2017 Landsat-8 composites via neutral VLM prompts and local NDVI shifts further confirms cropland expansion in 5 of the 6 waterway-active communities, corroborating the economic hypothesis that cash transfers complement seasonal micro-irrigation by relieving liquidity constraints for seeds and fertilizer.

### Loss & Training
Representation learning is strictly decoupled from causal selection. On CelebA, SigLIP 2 (ViT-B/16) extracts 196 patch tokens (768-d) per image, and a TopK SAE ($m=9{,}216 = 12\times 768$, $k=20$, unit-norm decoder columns) is trained with mean-squared reconstruction loss using Adam (learning rate $5\times 10^{-4}$, gradient clipping at 1, 20 epochs); images are encoded via mean-pooled patch tokens. For Uganda YOP and Ghana LEAP 1000, 100M-parameter Prithvi-EO extracts 12th-layer mean embeddings, whitened on national grids before training TopK SAEs ($k=25$, 2,000 epochs, learning rate $2\times 10^{-4}$, hidden width $1{,}024$ for Uganda and $4{,}096$ for Ghana). Default NEXIS hyperparameters are sparse post-TopK codes $\bm{Z}$, linear interaction test, Bonferroni FWER correction, $\alpha=0.05$, spectral gap $\rho=0.5$, and terminal backward certification (with the interleaved backward step disabled by default). NEXIS itself runs in under 5 minutes on CPU, while SAE training and VLM labeling each take 0.5–2 hours on a single H100 GPU.

## Key Experimental Results

### Main Results
The paper validates NEXIS quantitatively on a controlled CelebA semi-synthetic benchmark (ground-truth direct modifiers `Wearing_Hat` and `Eyeglasses`, mapped to principal SAE coordinates 5348 and 5537 out of 9,216; 50 seeds per cell) and demonstrates real-world discovery on two satellite-augmented African anti-poverty programs.

| Benchmark / DGP | Test Variant | Min $n^\star$ for Mean IoU $\ge 0.95$ ($\eta=5$) | Mean IoU ($n=2000, \eta=5$) | Key Comparison |
|---|---|---|---|---|
| CelebA Linear CATE (sparse $\bm{Z}$) | Linear (default) | **750** | **1.00** | Exact recovery $\{5348, 5537\}$ in all 50/50 runs |
| CelebA Linear CATE (sparse $\bm{Z}$) | GCM (Quadratic / LightGBM) | 2000 / 2000 | 0.98 / 0.98 | Doubly robust but lower sample efficiency than linear |
| CelebA Linear CATE (sparse $\bm{Z}$) | PCM (Quadratic / LightGBM) | 3500 / 3500 | 0.60 / 0.59 | Sample splitting imposes a $1/\sqrt{2}$ statistic penalty |
| CelebA U-shape CATE ($\bm{Z}_{\mathrm{pre}}$) | Linear / GCM (Quad & LightGBM) | Never | 0.00 | Blind to zero-covariance non-monotone heterogeneity |
| CelebA U-shape CATE ($\bm{Z}_{\mathrm{pre}}$) | PCM (LightGBM / Quadratic) | **1000** / 3500 | **1.00** / 0.77 | Only family capable of recovering non-monotone modifiers |
| CelebA Linear CATE (baseline) | Marginal (unadjusted / FWER) | Never | Precision collapses (<0.1 unadjusted) | False positives grow with $n$ and $\eta$ (power paradox) |

| Anti-Poverty Program & Outcome | Pool Size $m$ | Marginal Screen Hits (uncorrected) | NEXIS Certified / Candidates | Highlighted Discoveries (Active vs. Inactive GATE) |
|---|---|---|---|---|
| Uganda YOP · Skilled Employment ($n=2{,}082$) | 170 (146 SAE + 24 cov.) | 71 | **3 certified** + 2 candidates | Karamojong ($-0.030$ vs. $+0.372$); Pallisa ($+0.674$ vs. $+0.288$); Vegetation spatial heterogeneity ($+0.214$ vs. $+0.373$) |
| Uganda YOP · Log Business Assets ($n=2{,}082$) | 170 (146 SAE + 24 cov.) | 45 | **1 certified** + 1 candidate | NDVI greenness ($+0.668$ vs. $+0.552$); candidate: Structured agricultural landscape ($+0.368$ vs. $+0.649$) |
| Ghana LEAP 1000 · Monthly Expenditure ($n=2{,}331$) | 167 (131 SAE + 12 spectral + 24 cov.) | 18 | **2 certified** + 0 candidates | Ephemeral waterways ($+42.9$ vs. $+6.0$ GH¢/mo); Closed-canopy forest ($+56.2$ vs. $+6.4$ GH¢/mo) |

### Ablation Study
Ablations on CelebA vary dictionary construction, NEXIS algorithmic components, and the number of direct modifiers $r$ around the default setup ($k=20$, sparse $\bm{Z}$, linear test, FWER, $\rho=0.5$, terminal backward step, $r=2$).

| Config | Key Metric | Note |
|---|---|---|
| Full default ($k=20, \bm{Z}, \rho=0.5$) | IoU **1.000** ($n=2000, \eta=5$); macro P 0.808 / R 0.750 / IoU 0.745 | Precision crosses 0.95 at $n=350$ ($\eta=5$); recall crosses 0.95 at $n=750$ |
| Independently trained SAE replica | IoU 0.920 ($n=2000, \eta=5$); macro P 0.745 / R 0.729 | Confirms no train/eval leakage; best marginal baseline macro P is only 0.312 |
| Lower SAE sparsity ($k=5$) | Recall onset unchanged ($n=750$); precision $\ge 0.95$ delayed to $n=5000$ | Overly tight $k$ spreads attribute signal across correlated coordinates |
| Dense pre-activations $\bm{Z}_{\mathrm{pre}}$ | Precision $\ge 0.95$ slightly delayed to $n=500$; FWER marginal picks ~600 dims | Sparse post-TopK codes are near-orthogonal and more sample-efficient |
| w/o terminal backward step (forward only) | Precision $\ge 0.95$ degrades from $n=350$ to $n=2000$ (0.72 at $n=500, \eta=10$) | Terminal backward certification is critical for pruning residual companions |
| Spectral gap $\rho \in \{0, 0.2, 0.8\}$ | $\rho=0/0.2$ erodes high-power precision; $\rho=0.8$ delays recall ($\eta=7$ at $n=2000$) | $\rho=0.5$ balances blocking entangled residuals against keeping weaker principals |
| No direct modifier ($r=0$, 200 seeds $\times$ 11 $n$) | Any-FD rate $\le 0.015$ at every $n$; **0.003** pooled across 2,200 runs | Well below $\alpha=0.05$; unadjusted marginal screening has 99.5%–100% FD rate |
| $r=1$ / $r=3$ direct modifiers | $r=1$: macro IoU 0.734, prognostic feature selected 0/2,100 times; $r=3$: IoU 0.953 ($n=2000, \eta=5$) | Cleanly ignores purely prognostic attributes; $r=3$ slows on lower-AUC `Sideburns` (AUC 0.805) |

### Key Findings
- **Terminal backward certification and spectral-gap gating serve complementary roles**: removing the terminal backward step pushes the sample size needed for 0.95 precision from 350 to 2,000, whereas an interleaved backward step changes no run on near-orthogonal $r=2$ codes. Meanwhile, supervised screening-off probes on CelebA show that principal coordinates capture 94%–96% of held-out attribute information yet still fail exact conditional independence ($p<10^{-14}$), explaining why $\rho=0.5$ is needed in finite samples to block residual leakage at high signal-to-noise ratios.
- **Graceful degradation under controlled Principal Alignment violation**: when the `Wearing_Hat` principal coordinate is randomly split into two complementary halves—expanding the true Markov boundary from 2 to 3 coordinates—NEXIS requires more samples ($n=3500$ vs. $750$ for 0.95 IoU) but still recovers the exact 3-coordinate boundary in 50/50 runs at $n=10^4$, whereas Bonferroni marginal screening selects 47.9 coordinates on average (precision 0.06).
- **Environmental factors outweigh demographics across both anti-poverty trials**: in both Uganda YOP and Ghana LEAP 1000, no individual- or household-level survey demographic (age, sex, parental education, household composition) survives NEXIS selection; every certified discovery reflects either post-conflict regional market connectivity or satellite-derived ecological complementarity (vegetation greenness, seasonal waterways, closed-canopy forest).

## Highlights & Insights
- **Formalizing the Experimental Power Paradox**: rather than treating false positives in high-dimensional HTE discovery as a multiple-testing nuisance, the paper demonstrates that marginal screening is consistent for the wrong target ($\mathcal{M}^\star$) whenever representations are entangled, making increased statistical power actively harmful to precision.
- **Sidestepping post-selection inference via terminal all-subset certification**: by using forward search to shrink the candidate pool to a handful of coordinates and then checking every subset at level $\alpha/m$, NEXIS guarantees that any false discovery is tested against the fixed, unknown ground-truth set $\mathcal{S}^\star$, delivering valid family-wise error control without sample splitting.
- **A transferable blueprint from unstructured tokens to policy hypotheses**: pairing mechanistic interpretability tools (TopK SAEs + VLM contrast labeling) with econometric identification (CATE Markov blankets + RDD-DiD parallel trends) yields an auditable pipeline that can be transferred directly to clinical notes, medical imaging, or audio records to generate testable mechanism hypotheses for intervention redesign.

## Limitations & Future Work
- **Untestable structural assumptions in field deployments**: Measurement Sufficiency, Representation Sufficiency, and Principal Alignment are necessary for causal and interventional readings, yet cannot be verified without ground-truth labels in real-world programs; as the authors emphasize, empirical discoveries remain exploratory hypotheses pending field validation.
- **Multilevel clustering and small active-cluster counts**: in Uganda YOP, primary inference treats individuals as independent despite group-level treatment randomization and community-level satellite tiles; clustering by treatment group with district fixed effects pushes all four environmental modifiers below the $\alpha/m$ certification bar. Likewise, LEAP 1000's certified satellite features are active in only 6 and 5 communities, where community wild cluster bootstrap $p$-values rise to 0.015 and 0.056.
- **Signal-ratio restriction of the spectral gap and linearity in empirical runs**: setting $\rho=0.5$ asymptotically blocks any true direct modifier whose standardized conditional signal is less than half that of a previously selected modifier regardless of sample size, and relying on the linear test in the African case studies may miss threshold or non-monotone effects in continuous spectral indices. Future work can incorporate household-level GPS, multiscale SAE dictionaries (e.g., Matryoshka SAEs), and cluster-robust randomization tests.

## Related Work & Insights
- **vs Causal Forests & Meta-Learners (Wager & Athey, 2018; Nie & Wager, 2021)**: these estimators flexibly predict pointwise CATEs and can wrap deep encoders, but offer no interpretable characterization of direct interactors; NEXIS borrows R-learner pseudo-outcomes for its GCM/PCM variants while shifting the objective from prediction to exact Markov-blanket identification.
- **vs Causal Trees, Rule Ensembles & Post-Hoc Variable Importance (Athey & Imbens, 2016; Bargagli-Stoffi et al., 2020; Hines et al., 2022)**: rule-based and post-hoc methods provide human-readable outputs on curated tabular features, yet are not designed to disentangle direct interactors from correlated proxies in high-dimensional multimodal representations; NEXIS automates concept generation via SAEs and enforces conditional non-redundancy.
- **vs Image-Based HTE Clustering (Jerzak et al., 2023) & Exploratory Causal SAE Discovery (Mencattini et al., 2025)**: Jerzak et al. previously applied binary clustering on older 3-band satellite imagery for YOP in a single marginal comparison, while Mencattini et al. targeted unstructured outcomes; NEXIS brings fine-grained SAE + VLM discovery to pre-treatment modifiers with provable conditional selection guarantees.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First formulation of causal and interpretable HTE direct-interactor identification as Markov-blanket discovery over sparse foundation-model dictionaries, anchored by the Experimental Power Paradox.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Comprehensive semi-synthetic ablations on CelebA and compelling real-world deployments in Uganda and Ghana, though strict multilevel clustered inference weakens statistical power on several empirical environmental discoveries.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp progression from causal graphical intuition and proofs to practical variants and transparent discussion of structural and statistical caveats.
- Value: ⭐⭐⭐⭐⭐ Establishes a clean, reusable bridge between mechanistic interpretability, causal discovery, and evidence-based policy evaluation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] Causal Inference Under Threshold Manipulation: Bayesian Mixture Modeling and Heterogeneous Treatment Effects](../../AAAI2026/causal_inference/causal_inference_under_threshold_manipulation_bayesian_mixtu.md)
- [\[ICLR 2026\] Debiased Front-Door Learners for Heterogeneous Effects](../../ICLR2026/causal_inference/debiased_front-door_learners_for_heterogeneous_effects.md)
- [\[AAAI 2026\] Learning Subgroups with Maximum Treatment Effects without Causal Heuristics](../../AAAI2026/causal_inference/learning_subgroups_with_maximum_treatment_effects_without_causal_heuristics.md)
- [\[ICML 2026\] Rank-Learner: Orthogonal Ranking of Treatment Effects](../../ICML2026/causal_inference/rank-learner_orthogonal_ranking_of_treatment_effects.md)
- [\[ICLR 2026\] Matching without Group Barrier for Heterogeneous Treatment Effect Estimation](../../ICLR2026/causal_inference/matching_without_group_barrier_for_heterogeneous_treatment_effect_estimation.md)

</div>

<!-- RELATED:END -->

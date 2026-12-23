---
title: >-
  [Paper Note] Shift-Aware Score Transport for Privacy Auditing Without Retraining
description: >-
  [ICLR 2027][Safety][Privacy Auditing] A black-box observational privacy auditing framework that transports OOD non-member MIA scores in pretrained representation space and calibrates extrapolation error via within-OOD slab tasks for stable, tighter mu-GDP lower bounds.
tags:
  - ICLR 2027
  - Safety
  - Privacy Auditing
  - Membership Inference Attack
  - Distribution Shift
date: 2026-12-19
content_hash: eee0487110ad8af6
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/shift-aware_score_transport_for_privacy_auditing_without_retraining/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/shift-aware_score_transport_for_privacy_auditing_without_retraining/) for clean math rendering, diagrams, and cross-venue search.

# Shift-Aware Score Transport for Privacy Auditing Without Retraining

**Conference**: ICLR 2027  
**arXiv**: [2610.31549](https://arxiv.org/abs/2610.31549)  
**OpenReview**: [https://openreview.net/forum?id=ruNZQYtXsp](https://openreview.net/forum?id=ruNZQYtXsp)  
**Area**: Safety  
**Keywords**: Privacy Auditing, Membership Inference Attack, Distribution Shift, Counterfactual Score Transport, Differential Privacy  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/shift-aware_score_transport_for_privacy_auditing_without_retraining/](https://en.papernotes.org/ICLR2027/llm_safety/shift-aware_score_transport_for_privacy_auditing_without_retraining/)  

## TL;DR
This paper introduces a black-box observational privacy auditing framework that reconstructs missing in-distribution (IID) non-member membership-inference scores from out-of-distribution (OOD) non-members via counterfactual score transport in pretrained representation space, paired with a within-OOD slab-extrapolation calibration that yields stable and tighter $\mu$-GDP privacy lower bounds under distribution shift without retraining.

## Background & Motivation
Privacy auditing empirically lower-bounds the privacy leakage of machine learning models—for instance under the $\mu$-Gaussian Differential Privacy ($\mu$-GDP) scale—by running membership inference attacks (MIAs) to separate training-set members from non-members. Most existing auditing protocols avoid confounding by intervening in training: retraining models on neighboring datasets (Jagielski et al., 2020; Nasr et al., 2023), inserting canary examples, or randomizing candidate inclusion inside a single run (Steinke et al., 2023; Mahloujifar et al., 2025). For already-deployed third-party APIs or large foundation models, however, retraining and training-time randomization are infeasible due to access or compute constraints, forcing auditors into an observational black-box setting with fixed sets of known members and non-members.

Without randomized inclusion, observational auditing immediately runs into distributional confounding: the available known non-members often come from an out-of-distribution (OOD) population shaped by temporal drift, data-source differences, or visual corruptions rather than the training distribution. Under covariate shift, MIA scores capture domain differences alongside membership, conflating membership inference with shift detection and severely overestimating privacy leakage. Existing post-hoc workarounds face sharp trade-offs: generative approaches such as Panoramia train an auxiliary generative model on members and must account for real-vs-synthetic mismatch, while explicit global or propensity-weighted shift corrections (Cebere et al., 2026) rely heavily on support overlap and accurate propensity estimation, collapsing toward loose or near-zero bounds as the shift intensifies.

Even though true IID non-member scores are unobservable, the auditor has both the representation-to-score relationship of OOD non-members and the target representation distribution of known members. By leveraging a frozen external pretrained encoder, one can learn the conditional non-member score mechanism on OOD data and transport it to the target covariate distribution. Yet nominal transport alone can still overestimate privacy leakage when target covariates require extrapolation beyond the source support or when conditional invariance is imperfect. **Core idea: transport OOD non-member MIA scores to the target representation distribution using linear residual or conditional quantile models, then partition OOD non-members into source and target slabs along the whitened OOD-to-IID mean-shift axis to fit a monotone upper-quantile error-growth envelope that conservatively corrects the nominal privacy lower bound.**

## Method

### Overall Architecture
Given black-box access to a fixed target model, known members $\mathcal{D}_M$, and OOD non-members $\mathcal{D}_N^Q$, the auditor first splits each population into disjoint reference and audit sets and embeds all inputs using a frozen external pretrained encoder (DINOv2-B/14 for images, a separate frozen GPT-2 for text, or an auxiliary DLRM for click-through rate prediction). The pipeline runs in two coupled stages: first, counterfactual score transport learns the conditional relationship between representations and MIA scores on reference OOD non-members and evaluates it on reference member representations to produce transported non-member scores and a nominal $\mu$-GDP lower bound $\hat{\mu}_{\mathrm{trans}}$; second, shift-aware conservative calibration constructs controlled slab-extrapolation tasks inside the reference OOD pool along the whitened OOD-to-IID shift axis, fits a 95th-percentile error-growth envelope over displacement-error pairs, and subtracts the predicted error $\hat{r}$ at the target displacement $d^*$ to obtain $\hat{\mu}_{\mathrm{corr}} = [\hat{\mu}_{\mathrm{trans}} - \hat{r}]_+$, wrapped in 200 reference-set bootstrap replicates for finite-sample uncertainty.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Black-Box Members & OOD Non-Members<br/>Reference / Audit Split + Frozen Pretrained Encoder"] --> B["Counterfactual Score Transport<br/>Linear Residual / Conditional Quantile to Target Covariates"]
    B --> C["Nominal Transported Bound<br/>Audit Member Scores vs Transported Scores"]
    A --> D["Whitened Shift Axis & Slab-Extrapolation Calibration<br/>50 Source/Target Slabs Along OOD→IID Direction"]
    D --> E["Error-Growth Envelope & Conservative Correction<br/>95% Monotone Quantile Regression + Bootstrap LCB"]
    C --> E
    E --> F["Corrected μ-GDP Privacy Lower Bound"]
```

### Key Designs

**1. Counterfactual Score Transport: Reconstructing Missing IID Non-Member Scores Under Conditional Invariance**

Under covariate shift, the true IID non-member score CDF $F_{S_N^P}$ is unobserved, but for a fixed deterministic scoring rule, conditioning on a sufficiently informative representation $Z$ motivates conditional score invariance ($S_N \perp D \mid Z, A=-1$). The auditor learns the conditional score mechanism from reference OOD non-members and integrates it over the target covariate distribution supplied by reference members using two residual-MLP estimators. **Linear residual transport** fits the conditional mean $\hat{m}(z)$ via MSE regression, preserves each audit OOD non-member's residual $\hat{\epsilon}_i^Q = s_i^{Q,\text{aud}} - \hat{m}(z_i^{Q,\text{aud}})$, and shifts it to sampled reference member covariates $z'_{i,b}$ as $\tilde{s}_{i,b}^{P,lr} = \hat{m}(z'_{i,b}) + \hat{\epsilon}_i^Q$. **Conditional quantile transport** minimizes the pinball loss across a 13-point quantile grid ($\mathcal{T} \subset [0.005, 0.995]$) to estimate $\hat{q}_\tau(z)$, maps each audit non-member to its conditional rank $\hat{\tau}_i$, and evaluates the same rank at target covariates as $\tilde{s}_{i,b}^{P,qr} = \hat{q}_{\hat{\tau}_i}(z'_{i,b})$.

To reduce anchor sampling variance without averaging individual scores (which would distort score tails), both estimators draw $B=100$ independent member anchors per record, average the replicate empirical CDFs into $\tilde{F}_{S_N^P}$, and extract evenly spaced quantiles by linear interpolation according to each record's score ranking. Linear residual transport assumes an additive location shift and remains stable when source support is sparse, whereas conditional quantile transport captures covariate-dependent variance, skewness, and tail shifts when support overlap is adequate. In practice, the authors report the larger corrected lower bound across the two variants.

**2. Whitened Shift Axis & Slab-Extrapolation Calibration: Turning Unobservable Extrapolation Into Observable Within-OOD Tasks**

Using propensity-binned Probability Integral Transform (PIT) diagnostics, the authors show that nominal transport fails in two ways: insufficient support overlap requiring extrapolation, and imperfect conditional invariance (where IID non-member PIT curves fall below the diagonal on CINIC-10 and DomainNet, indicating higher true IID non-member scores than predicted and thus anti-conservative bounds). Because true IID non-member scores are hidden, the key move is to construct surrogate extrapolation tasks entirely inside the observed reference OOD non-members along the same direction as the real OOD-to-IID shift.

Specifically, the method computes a Ledoit–Wolf shrinkage covariance estimate $\widehat{\Sigma}_Q$ of the reference OOD representations and applies the whitening map $W = \widehat{\Sigma}_Q^{-1/2}$ so high-variance or correlated coordinates do not dominate the geometry. In whitened space, the unit shift axis, per-sample signed displacement, and target extrapolation distance are defined as:

$$\mathcal{O} = \frac{W(\bar{z}_M^P - \bar{z}_N^Q)}{\|W(\bar{z}_M^P - \bar{z}_N^Q)\|}, \qquad d(z) = \langle W(z - \bar{z}_N^Q), \mathcal{O} \rangle, \qquad d^* = \|W(\bar{z}_M^P - \bar{z}_N^Q)\|$$

Reference OOD non-members are sorted by $d(z)$. For 50 uniformly spaced fractions $f \in [0.1, 0.5]$, the bottom $f$-fraction forms a source slab and the top $f$-fraction forms a target slab, with smaller $f$ creating wider mean separation $\Delta_f$. Refitting the exact same transport model on the source slab to predict scores on the target slab allows direct measurement of the transport-induced audit error against the observed target-slab scores: $e_f = \hat{\mu}(\tilde{\mathcal{S}}_f^{\text{pred}}; \mathcal{S}_M^{\text{ref}}) - \hat{\mu}(\mathcal{S}_f^{\text{obs}}; \mathcal{S}_M^{\text{ref}})$.

**3. Error-Growth Envelope & Conservative Correction: Bounding Target Audit Inflation With Finite-Sample Uncertainty**

Across the 50 calibration pairs $\{(\Delta_f, e_f)\}$, the auditor fits a linear $\tau=0.95$ quantile regression with a nonnegative slope constraint ($b \ge 0$) to form a monotone upper error-growth envelope $\hat{g}(\Delta) = \hat{a}_\tau + \hat{b}_\tau \Delta$. Evaluating this envelope at $\bar{d} = \max(d^*, \Delta_{\min})$ yields the conservative correction $\hat{r} = [\hat{g}(\bar{d})]_+$, producing the corrected privacy lower bound $\hat{\mu}_{\mathrm{corr}} = [\hat{\mu}_{\mathrm{trans}} - \hat{r}]_+$.

Theorem 1 proves that when $d^* \in [\Delta_{\min}, \Delta_{\max}]$ and the real OOD-to-IID audit error's upper tail is no worse than the within-OOD calibration quantile at the same displacement (Assumptions 2–4), the corrected bound conservatively satisfies $\mathbb{P}(\hat{\mu}_{\mathrm{corr}} \le \hat{\mu}_{\mathrm{oracle}}) \ge \tau - \eta$. To account for reference-set sampling variability, the entire transport-and-calibration pipeline is wrapped in 200 median-bias-corrected bootstrap resamples, splitting the 0.05 error budget evenly into 0.025 for the privacy hypothesis test and 0.025 for bootstrap uncertainty. Appendix E further provides an optional distribution-level realization that linearly shrinks the nominal transported quantile function toward the member score distribution until the induced lower bound no longer exceeds $\hat{\mu}_{\mathrm{corr}}$.

### Loss & Training
Both transport variants share a lightweight residual MLP backbone (input projection to 256 dims, two width-256 residual blocks, 128-dim hidden layer, GELU activations, LayerNorm, and 0.1 dropout); image benchmarks concatenate a one-hot class encoding and transport within each class, while arXiv text auditing omits class conditioning. Models are trained strictly on reference data with Adam (learning rate $10^{-3}$, weight decay $10^{-4}$, up to 250 epochs, 20% validation split, early stopping with patience 20 and min delta $10^{-4}$) using MSE for linear transport and 13-quantile pinball loss for quantile transport. A full audit fits $(200+1)\times 50 = 10{,}100$ lightweight MLPs—taking 1.13–2.75 hours on a single NVIDIA Tesla V100 GPU—with zero retraining of the target model.

## Key Experimental Results

### Main Results
Evaluations span image classification (CIFAR-10-C brightness corruptions at severities 1–5, CINIC-10 natural source shift, DomainNet Real-to-Painting domain shift), language modeling (fine-tuned GPT-2 trained on Feb 2023 arXiv papers audited with Feb 2026 OOD papers), and click-through rate prediction (Criteo 7-day and 23-day temporal shifts in Appendix C.4). All runs use loss-based MIAs and one-run $f$-DP / $\mu$-GDP auditing across 5 seeds (table reports the exact $\mu$ bounds stated in the paper; global and conditional baselines from Cebere et al. are plotted in Figure 3 and degrade toward near-zero as shift grows).

| Benchmark & Shift Type | Oracle IID ($\mu$) | Uncorrected OOD ($\mu$) | Corrected Residual ($\mu$) | Corrected Quantile ($\mu$) | Comparison vs Baselines & Oracle |
|---|---|---|---|---|---|
| CIFAR-10-C Brightness (Level 5) | 0.76 | 1.51 (severe inflation) | Conservative (below quantile) | 0.42 | Removes ~2x inflation; global/conditional baselines collapse near zero |
| CINIC-10 Natural Source Shift | 0.76 | 2.00 (severe inflation) | Conservative | 0.59 | Remains conservative and close to oracle, far tighter than Cebere et al. |
| DomainNet (Real → Painting) | 0.49 | Strong inflation | 0.31 | Lower than residual (sparse tail extrapolation) | Residual transport stays stable and tight under severe domain shift |
| arXiv Temporal Shift (2023 → 2026) | 1.49 | Strong inflation | 1.37 | 1.39 | Location-dominated shift; both variants closely track Oracle IID |
| Criteo CTR Temporal Shift (23 days) | Baseline | Strong inflation | Conservative | Tighter than residual | Transfers cleanly to tabular recommendation under natural temporal drift |

### Ablation Study
Appendices C.2, C.5, D.2, and D.3 ablate the conservative correction, slab count, calibration displacement range, multiple-testing correction, and synthetic failure boundaries.

| Ablation / Sensitivity Axis | Configurations Compared | Key Quantitative Observation | Note |
|---|---|---|---|
| w/o Conservative Correction | Nominal transport vs full method | Nominal transport still **exceeds Oracle IID** on multiple benchmarks | Score transport alone does not ensure validity; envelope subtraction is essential |
| Number of Calibration Fractions $|\mathcal{F}|$ | $20$ vs $50$ vs $100$ | Both transport variants yield consistent bounds within 1 std across all datasets | Insensitive to the calibration grid granularity |
| Truncated Displacement Range (D.2) | All 50 slabs vs smallest 25 / 33 slabs | DomainNet residual mean $\mu$ drops from 0.281 to 0.060 / 0.136; other benchmarks barely change | Predicted error still conservatively upper-bounds realized error even when $d^* > \Delta_{\max}$ |
| Bonferroni Correction (C.2) | Uncorrected vs 4 guess counts $c$ | Largest relative drop is 15.7% on CINIC-10 quantile transport (0.5262 → 0.4434) | Slightly more conservative without altering method ranking or conclusions |
| Synthetic Mean + Covariance Shift (D.3) | Shift level $t \in [0, 64]$, true $\mu=0.67$ | Residual outperforms quantile up to $t=16$; both fail at $t=64$ | Pinpoints extreme support disjointness as the fundamental failure mode |

### Key Findings
- **Clear complementarity between the two transport variants**: Linear residual transport is substantially more reliable when support overlap is sparse or shifts are largely location-based (DomainNet, synthetic shifts up to $t=16$), because conditional tail estimation degrades under extrapolation; conditional quantile transport yields tighter bounds when overlap is moderate and variance or tail shape shifts (CIFAR-10-C, CINIC-10, Criteo).
- **Strong empirical conservativeness of the error envelope**: Across every real benchmark, the 95th-percentile upper envelope fitted on within-OOD slabs strictly upper-bounds the realized transport error measured against the oracle at target displacement $d^*$.
- **Conservativeness cost in purely IID settings**: When non-members are already strictly IID, all shift-correction methods (both ours and baselines) sacrifice some privacy evidence due to precautionary error buffering; standard IID auditing remains preferable when IID status is guaranteed.
- **Real shifts combine mean and covariance changes**: Representation diagnostics in Appendix C.1 show substantial normalized mean and Frobenius covariance shifts across all benchmarks, confirming that scalar whitened mean displacement serves as an effective empirical proxy even when higher-order structure shifts simultaneously.

## Highlights & Insights
- **Turning unobservable cross-domain extrapolation into observable within-domain slab tasks**: Rather than relying on hard-to-estimate importance weights, slicing the OOD pool along the OOD-to-IID direction creates direction-aligned self-calibration tasks with ground-truth scores.
- **Whitened one-dimensional shift geometry**: Using Ledoit–Wolf shrinkage covariance whitening puts displacement in standardized source-deviation units, preventing high-variance noise dimensions from distorting the shift axis.
- **External frozen encoders decouple black-box constraints**: Transport and calibration depend solely on public pretrained encoders (DINOv2, GPT-2) and scalar MIA outputs, requiring no target gradients, hidden states, or training-pipeline access—a pattern directly transferable to black-box OOD calibration and post-hoc MIA debiasing.
- **Distribution-level retreat lemma**: Appendix E proves that raising non-member scores monotonically cannot increase correct membership guesses (Lemma 1), enabling faithful translation of the scalar $\mu$ penalty into a conservative transported score distribution via quantile-space interpolation toward member scores.

## Limitations & Future Work
- **Strong, hard-to-verify theoretical assumptions**: Theorem 1 requires $d^* \in [\Delta_{\min}, \Delta_{\max}]$ and assumes the real cross-domain audit error's upper tail does not exceed that of within-OOD slab extrapolations (Assumption 2); under severe support separation (synthetic $t=64$), both variants fail to produce meaningful bounds.
- **Scalar mean displacement cannot capture pure higher-order or multimodal shifts**: Ordering slabs along a single mean-difference axis $\mathcal{O}$ may underestimate extrapolation difficulty when domains share similar means but diverge sharply in covariance or cluster geometry; multi-axis or propensity-ordered slab constructions are natural extensions.
- **Non-trivial audit compute despite zero retraining**: Fitting 10,100 MLPs per audit takes 1.13–2.75 hours on a V100 GPU, which becomes costly when auditing many checkpoints; closed-form kernel estimators, shared-backbone multi-slab training, or analytical uncertainty bands could reduce runtime substantially.
- **Scope limited to loss-based MIA and covariate shift**: Experiments evaluate loss-based attacks under covariate shift; extending the framework to stronger reference-calibrated MIAs (e.g., LiRA) and class-support or label shifts remains open.

## Related Work & Insights
- **vs Cebere et al. (2026) (Zero-Run Shift-Corrected Auditing)**: They adjust observational audits via global shift composition or propensity-based conditional reweighting, which require strong support overlap and accurate propensity estimation and turn overly conservative under large shifts; this paper instead transports scores and calibrates extrapolation error via within-OOD slabs, preserving much tighter bounds at the cost of stronger empirical assumptions.
- **vs Panoramia (Kazmi et al., 2024)**: Panoramia trains a generative model on known members to synthesize pseudo non-members and uses a baseline classifier to discount synthetic-real mismatch, incurring generative modeling overhead; this paper avoids input synthesis altogether by transporting scalar MIA scores over frozen pretrained representations.
- **vs Bertran et al. (2023) / Thaker et al. (2026) (Quantile-Regression MIA)**: Prior works apply conditional quantile regression to construct example-dependent MIA thresholds or handle unseen classes (class-support shift); this paper targets covariate-shift privacy lower-bound auditing and introduces the slab-calibrated error-growth envelope to guard against extrapolation failure.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Pairing counterfactual score transport with whitened within-OOD slab-extrapolation calibration cleanly resolves the over-conservativeness vs. overestimation dilemma in retraining-free OOD auditing.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Spans vision, language, CTR recommendation, and synthetic failure-mode stress tests with thorough diagnostics, though stronger reference-based MIAs and large-scale LLM pretraining audits are not yet tested.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem formulation, transparent failure-mode diagnostics, well-motivated whitening geometry, and candid discussion of theoretical assumptions and boundaries.
- Value: ⭐⭐⭐⭐☆ Delivers a practical, plug-and-play black-box auditing recipe for deployed models where retraining is impossible, with clear engineering and methodological utility.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Auditing Agent Harness Safety](auditing_agent_harness_safety.md)
- [\[ICML 2025\] The Canary's Echo: Auditing Privacy Risks of LLM-Generated Synthetic Text](../../ICML2025/llm_safety/the_canarys_echo_auditing_privacy_risks_of_llm-generated_synthetic_text.md)
- [\[NeurIPS 2026\] A Unified Framework for Adversary-Aware Differential Privacy Bounds](../../NeurIPS2026/llm_safety/a_unified_framework_for_adversary-aware_differential_privacy_bounds.md)
- [\[ICLR 2027\] From Pixels to Privacy-Sensitive Features: An Information-Theoretic Framework for Reconstruction Bounds](from_pixels_to_privacy-sensitive_features_an_information-theoretic_framework_for.md)
- [\[ACL 2026\] Privacy-R1: Privacy-Aware Multi-LLM Agent Collaboration via Reinforcement Learning](../../ACL2026/llm_safety/privacy-r1_privacy-aware_multi-llm_agent_collaboration_via_reinforcement_learnin.md)

</div>

<!-- RELATED:END -->

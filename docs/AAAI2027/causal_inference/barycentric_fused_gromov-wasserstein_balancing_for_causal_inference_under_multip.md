---
title: >-
  [Paper Note] Barycentric Fused Gromov-Wasserstein Balancing for Causal Inference under Multiple Treatments
description: >-
  [AAAI 2027][Causal Inference][Multiple Treatments] CIHSI-Net uses a shared Wasserstein barycenter and fused structural matching to estimate heterogeneous single and interaction effects.
tags:
  - AAAI 2027
  - Causal Inference
  - Multiple Treatments
  - Optimal Transport
  - Representation Balancing
content_hash: ae394d9c22ead578
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/causal_inference/barycentric_fused_gromov-wasserstein_balancing_for_causal_inference_under_multip/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/causal_inference/barycentric_fused_gromov-wasserstein_balancing_for_causal_inference_under_multip/) for clean math rendering, diagrams, and cross-venue search.

# Barycentric Fused Gromov-Wasserstein Balancing for Causal Inference under Multiple Treatments

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2608.22024](https://arxiv.org/abs/2608.22024)  
**Area**: Causal Inference  
**Keywords**: multiple-treatment causal inference, heterogeneous treatment effects, optimal transport, Wasserstein barycenter, representation balancing  
**Web**: [https://en.papernotes.org/AAAI2027/causal_inference/barycentric_fused_gromov-wasserstein_balancing_for_causal_inference_under_multip/](https://en.papernotes.org/AAAI2027/causal_inference/barycentric_fused_gromov-wasserstein_balancing_for_causal_inference_under_multip/)  

## TL;DR
CIHSI-Net balances representations across treatment combinations using a shared Wasserstein barycenter and a fused Gromov-Wasserstein discrepancy, matching or improving on the strongest baseline's single and interaction effect estimation errors in two simulations.

## Background & Motivation
When multiple binary interventions can occur together, analysts want to know what each intervention does on its own, whether joint interventions produce more than their separate contributions, and how both answers vary with individual covariates. Observational data record only the combination actually received and its outcome. When treatment assignment depends on covariates, differences in outcomes can arise from either the treatments or differences between groups. CISI-Net uses pairwise optimal transport to reduce discrepancies between group representations, but each pair has its own transport plan, so improving one alignment need not improve the others.

Point-to-point distances leave a second problem unresolved: even if the total transport cost is low, neighboring points in a source group may be matched to distant points in the target group. This matters for heterogeneous effects because proximity in representation space should remain informative when borrowing evidence from other treatment groups. **Core Idea**: align each treatment combination to a single barycenter and constrain both point locations and distances between points under the same transport plan.

## Method

### Overall Architecture
The inputs are covariates $x$, a binary treatment vector $t$, and the observed outcome $y$. Shared Outcome Regression predicts outcomes from a covariate representation and a task embedding. During training, Barycentric Star Alignment and Fused Structural Matching regularize the representations alongside factual supervision. At inference time, the model holds $x$ fixed, varies $t$, and uses Effect Contrasts to recover heterogeneous single and interaction effects without recomputing the barycenter or transport plans.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Covariates and treatment vector"] --> B["Shared Outcome Regression"]
    B -->|Training: representations by pattern| C["Barycentric Star Alignment"]
    C --> D["Fused Structural Matching"]
    D -->|Balancing loss| F["Training objective"]
    B -->|Factual predictions and observed outcomes| F
    B -->|Inference: predictions by pattern| E["Effect Contrasts"]
    E --> G["Single and interaction effects"]
```

### Key Designs

**1. Shared Outcome Regression: rare combinations do not need their own model**

The covariate network $\phi$ represents the individual, the task network $t_w$ embeds the full binary treatment vector, and the outcome network $h$ predicts a scalar from their concatenation. Treatment combinations share the predictor but can produce different predictions for the same individual through their task embeddings. The model needs neither independent outcome heads nor a latent-variable generative specification. Appendix C uses two fully connected hidden layers in each network, a 64-dimensional covariate representation, and a 5-dimensional task embedding. The covariate representation uses fixed-scale batch normalization at its output because the transport cost is sensitive to feature scaling.

**2. Barycentric Star Alignment: give all combinations a shared reference**

The model groups the current covariate representations by the factual treatment combination to obtain empirical distributions $R_t$. It first finds a shared Wasserstein barycenter $R_b^*$ that minimizes the weighted sum of squared $W_2$ distances from the groups. The anchor is neither the untreated group nor an ordinary average of individual vectors. Appendix C re-estimates a free-support barycenter in each mini-batch using 16 equally weighted support points, uniform weights over included groups, and at most 100 barycenter updates. The anchor is shared for the current comparison, not held constant throughout training.

With $K$ binary treatments there are $L=2^K$ combinations, and all-pairs balancing requires $L(L-1)/2$ comparisons. With an update budget $L_b$ independent of $L$, estimating the barycenter takes at most $L_bL$ transport computations, followed by $L$ group-to-barycenter discrepancy evaluations (Proposition 2 and Appendix A.2). This compares the number of transport problems, not the time for each solve, and does not remove the exponential dependence of the number of combinations on $K$.

**3. Fused Structural Matching: constrain locations and geometry in one transport plan**

For each group-to-barycenter coupling, the fused Gromov-Wasserstein (FGW) discrepancy charges for Euclidean distances across distributions and for squared differences between within-group and within-barycenter pairwise distances. Equation (6) weights the feature term by $\eta$ and the structural term by $1-\eta$. These terms use the same coupling: sending neighbors to distant anchor points incurs a structural cost even if each match looks inexpensive in isolation. BFG-WB takes the weighted sum of the groups' FGW discrepancies to the same Wasserstein barycenter and uses it to regularize the covariate representations, not to change the observed outcomes.

**4. Effect Contrasts: take additive contrasts across outcomes for the same individual**

Under consistency, no interference, conditional ignorability, and overlap, the conditional mean potential outcome is identified by the observed conditional mean for the corresponding treatment combination (§3, Proposition 1). The conditional average single effect (CASE) compares turning on only treatment $k$ with turning every treatment off. The conditional average interaction effect (CAIE) is an alternating sum over a treatment set $S$; $t^{(+Q)}$ turns on only treatments in subset $Q$, so treatments outside $S$ remain off:

$$
\tau_{\mathrm{CAIE}}(S,x)=\sum_{Q\subseteq S}(-1)^{|S|-|Q|}\mu(x,t^{(+Q)}).
$$

At inference time, predictions from the shared regressor replace $\mu$. CASE does not average the increment over combinations of other treatments, and CAIE is not the interpretation of a signed coefficient for one treatment as an interaction.

### A Worked Example
To estimate how the first two promotions interact at a given covariate value, the model predicts the outcome with both on, only the first on, only the second on, and both off. Subtract the two single-promotion predictions from the joint prediction and add back the all-off prediction. If there is a third promotion, it stays off in all four predictions. A positive contrast means the joint increment exceeds the sum of the two separate increments at those covariates, not that both single effects must be positive.

### Loss & Training
The training objective combines factual mean squared error, BFG-WB, and L2 regularization of network weights. Factual errors are weighted by the inverse empirical marginal frequency of each combination so that common patterns do not dominate supervision; this is not inverse-probability estimation using individual conditional propensity scores. The main comparison uses $\alpha=1.0$ and $\eta=0.6$ (§5 and Appendix C). The balancing loss acts on representations during training; varying the treatment vector at inference time does not require observed counterfactual labels.

Theorems 1–2 bound effect estimation errors by factual error terms scaled by $1/p(t)$ and a barycentric balancing term. In addition to identification assumptions, the bounds require an invertible representation, a Lipschitz conditional squared loss in representation space, and uniform BFG-WB weights. The proof first controls cross-group loss differences with $W_1$, then uses the triangle inequality through the shared anchor to control pairwise distances, and finally uses the nonnegative FGW structural term to obtain $W_1(R_t,R_b^*)\le F(R_t,R_b^*)/\eta$ (Appendix A.3). The proof does not guarantee learned invertibility or establish the same bound using the structural term alone.

## Key Experimental Results

### Main Results
Both simulations use 3 binary treatments and 50,000 samples, split 60% / 10% / 30% for training, validation, and testing. Results give means ± standard deviations over 100 independent runs. Assignment depends on covariates; Simulation 2 removes only the interaction terms from the outcome generator. Estimation error is the expected squared difference between predicted and true effects over the marginal covariate distribution (Eqs. (7)–(8); lower is better). The table selects representative entries from Table 1, for which CISI-Net has the lowest baseline means.

| Dataset | Metric | CIHSI-Net | CISI-Net |
|---|---|---:|---:|
| Simulation 1 (with interactions) | CASE, $k=1$ | 0.19 ± 0.04 | 0.22 ± 0.04 |
| Simulation 1 (with interactions) | CAIE, $S=\{2,3\}$ | 0.08 ± 0.05 | 0.11 ± 0.04 |
| Simulation 1 (with interactions) | CAIE, $S=\{1,2,3\}$ | 0.24 ± 0.04 | 0.31 ± 0.08 |
| Simulation 2 (without interactions) | CASE, $k=3$ | 0.16 ± 0.12 | 0.16 ± 0.05 |
| Simulation 2 (without interactions) | CAIE, $S=\{1,2,3\}$ | 0.09 ± 0.04 | 0.11 ± 0.09 |

### Ablation Study
Table 2 aggregates errors across single effects or interaction terms in Simulation 1. Configurations without a barycenter but with a penalty use pairwise comparisons; the no-penalty row does not balance representations.

| Config | Average CASE error | Average CAIE error |
|---|---:|---:|
| No balancing penalty | 0.27 ± 0.06 | 0.24 ± 0.02 |
| Pairwise W | 0.22 ± 0.03 | 0.22 ± 0.03 |
| Pairwise GW | 0.25 ± 0.06 | 0.24 ± 0.03 |
| Pairwise FGW | 0.22 ± 0.02 | 0.23 ± 0.02 |
| Barycenter + W | 0.22 ± 0.04 | 0.21 ± 0.02 |
| Barycenter + GW | 0.22 ± 0.04 | 0.22 ± 0.03 |
| Barycenter + FGW | 0.19 ± 0.04 | 0.18 ± 0.02 |

### Key Findings
- In the simulation with interactions, mean three-way interaction error falls from 0.31 with CISI-Net to 0.24 with CIHSI-Net. In the simulation without interactions, the third treatment's CASE mean error is 0.16 for both models; not every comparison should be described as a significant improvement.
- Pairwise FGW has an average CAIE error of 0.23, slightly higher than the 0.22 of pairwise W, whereas barycenter + FGW outperforms barycenter + W. The benefit of the structural term depends on the alignment strategy, at least in this ablation; it does not follow from swapping the discrepancy alone.
- Appendix D.1, Table A2, reports 8.21 seconds per epoch for CIHSI-Net versus 5.98 for CISI-Net at $K=2$. At $K=8$, it reports 48.32 versus 1529.83 seconds. Batch sizes match within a given $K$ but differ across settings, so these measurements cannot independently establish a time complexity curve.
- In mobile payment data, the estimated three-way interaction among the promotions changes from negative in low-usage groups to positive in high-usage groups (§6, Figure 4). Some bootstrap intervals in Appendix E.2 include zero; the sign change is a model estimate from observational data, not direct verification of a behavioral mechanism.

## Highlights & Insights
- Estimating the barycenter and computing the balancing penalty are distinct: squared $W_2$ defines the shared reference, and FGW scores the group-to-reference comparisons. That distinction is more precise than calling it an FGW barycenter and explains why the shared anchor and structural term can be ablated separately.
- The analysis puts treatment frequency and representation shift into the same error decomposition. Inverse-frequency weighting for outcome regression and representation balancing during training address different terms, so one does not replace the other.

## Limitations & Future Work
- Representation balancing does not resolve unmeasured confounding or missing overlap, and the training objective does not enforce the invertibility and Lipschitz conditions in the bounds. The marketing data lack counterfactual ground truth, so stability analysis is not a test of identification.
- Higher-order effects add and subtract multiple potential outcome predictions, and rare combinations can still limit accuracy. Future evaluations could report support and uncertainty by treatment combination and covariate region; the authors also propose an FGW barycenter to unify the anchor's feature and geometry objectives.

## Related Work & Insights
- **vs CISI-Net**: Both share outcome prediction across treatment combinations through task embeddings, but CISI-Net uses pairwise Wasserstein balancing, whereas CIHSI-Net uses a shared barycenter and fused structural matching.
- **vs NCoRE / TECE-VAE**: NCoRE explicitly models relations among combinations, while TECE-VAE uses a latent-variable generative model. CIHSI-Net combines a shared outcome regressor with distributional regularization instead of assigning separate modules to individual relations or specifying a latent-variable generative process.

## Rating
- Novelty: 4/5. Combining a shared anchor with fused structural matching addresses a specific difficulty of multi-treatment balancing.
- Experimental Thoroughness: 4/5. Simulations, ablations, and a real-data application complement one another, but real data lack ground-truth effects.
- Writing Quality: 4/5. The estimands, implementation, and proofs have distinct roles, though the theoretical dependencies are clearer with the appendix.
- Value: 4/5. The method is relevant when effects vary across treatment combinations and each pattern has observational support.

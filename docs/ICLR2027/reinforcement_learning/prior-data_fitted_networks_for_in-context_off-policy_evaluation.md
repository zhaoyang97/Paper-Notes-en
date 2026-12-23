---
title: >-
  [Paper Note] Prior-Data Fitted Networks for In-Context Off-Policy Evaluation
description: >-
  [ICLR 2027][Reinforcement Learning][Off-Policy Evaluation] InCOPE pretrains a prior-data fitted network on synthetic tabular OPE tasks to predict target-policy returns in a single forward pass, cutting MAE by 19.7%-67.1% over the best baselines across four domains.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Off-Policy Evaluation
  - Prior-Data Fitted Networks
  - In-Context Learning
date: 2026-12-19
content_hash: ef305600ff7211b7
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/prior-data_fitted_networks_for_in-context_off-policy_evaluation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/prior-data_fitted_networks_for_in-context_off-policy_evaluation/) for clean math rendering, diagrams, and cross-venue search.

# Prior-Data Fitted Networks for In-Context Off-Policy Evaluation

**Conference**: ICLR 2027  
**arXiv**: [2610.34035](https://arxiv.org/abs/2610.34035)  
**OpenReview**: [https://openreview.net/forum?id=oCe9jXGzQE](https://openreview.net/forum?id=oCe9jXGzQE)  
**Area**: Reinforcement Learning  
**Keywords**: Off-Policy Evaluation, Prior-Data Fitted Networks, In-Context Learning, Markov Decision Processes, Small-Sample Estimation  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/prior-data_fitted_networks_for_in-context_off-policy_evaluation/](https://en.papernotes.org/ICLR2027/reinforcement_learning/prior-data_fitted_networks_for_in-context_off-policy_evaluation/)  

## TL;DR
This paper introduces InCOPE, a prior-data fitted network for finite tabular MDPs that pretrains on synthetic off-policy evaluation tasks with exact dynamic programming labels so a frozen network can estimate target-policy returns in a single forward pass from limited behavior-policy logs, reducing MAE by 19.7%–67.1% over the strongest baseline across four domains.

## Background & Motivation
In high-stakes or costly settings such as healthcare, intelligent tutoring, online advertising, and ridesharing dispatch, deploying untested policies online is unsafe or impractical. Off-policy evaluation (OPE) estimates a target policy's expected cumulative return solely from trajectories collected under a behavior policy. Existing OPE estimators—including importance sampling (WPDIS), value-based and model-based methods (FQE, MB-OPE), marginalized density-ratio estimators (Tabular-MIS), and doubly robust or ensemble approaches (DR-PPI, OPERA)—work well with abundant single-task data, but degrade sharply when offline trajectories are scarce and behavior–target policy mismatch is large: importance weights suffer from high variance, while model- and value-based estimators fitted only on the current log yield biased estimates for rarely observed state–action pairs.

Meanwhile, prior-data fitted networks (PFNs) have demonstrated that pretraining on synthetic datasets sampled from a task prior can yield reusable in-context predictors for tabular prediction (TabPFN), causal inference (CausalPFN, Do-PFN), and policy learning (ICR-RL, PFN-RL). Extending PFNs to sequential OPE, however, is nontrivial: rather than mapping static features to labels, the predictor must infer multi-step cumulative returns of a specified state-dependent target policy from finite behavior-policy observations while accounting for transition dynamics. Existing auxiliary-information OPE methods (such as diffusion-based trajectory stitching in STITCH-OPE or rollout-calibrated PERRY) still rely on generating auxiliary trajectories or fitting task-specific components at inference time instead of encoding cross-task prior knowledge directly into a frozen in-context value predictor.

This paper leverages the fact that exact target-policy values can be computed by finite-horizon dynamic programming in synthetic tabular MDPs, casting OPE as Bayesian posterior-mean approximation under a joint prior over MDPs, policy pairs, and behavior trajectories. **Core idea: pretrain a structured prior-data fitted network (InCOPE) on synthetic tabular OPE tasks with exact DP labels, then freeze its parameters at test time to estimate target-policy returns in one forward pass via state–action encoding, policy-conditioned transition propagation, and scale-adaptive readout.**

## Method

### Overall Architecture
InCOPE operates in two phases: synthetic prior pretraining and frozen in-context evaluation. During pretraining, source MDPs, trajectory budgets, behavior policies, and target policies are sampled from a joint task prior; the simulator generates finite behavior-policy logs for deterministic context construction and computes exact finite-horizon DP returns as supervision. At test time, the frozen network takes a new task's behavior log, target policy, and known specification (initial state distribution, discount factor, horizon, and optional action attributes), encodes state–action statistics, propagates representations through estimated transitions under the target policy, and outputs a dynamically scaled return estimate in a single forward pass.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Synthetic OPE Task Prior<br/>Sample MDPs and behavior/target policies"] --> B["Prior Task Modeling & Loss Scaling<br/>Generate behavior logs and exact DP labels"]
    C["New Task Input<br/>Behavior log + target policy + task settings"] --> D["State-Action Context Encoding<br/>25-D features + within-state action attention"]
    B -->|Supervised pretraining| D
    D --> E["Policy-Conditioned Transition Propagation<br/>Policy pooling + state attention + transition update"]
    E --> F["Scale-Adaptive Value Estimation<br/>Initial/policy pooling + dynamic output scale"]
    F --> G["Predicted Target-Policy Expected Return"]
```

### Key Designs

**1. Prior Task Modeling & Loss Scaling: defining a Bayes-optimal OPE target under a joint task prior**

Single-task OPE lacks cross-task inductive support under scarce data and severe policy shift, whereas pooling multiple task families naively allows domains with larger return magnitudes to dominate pretraining gradients. InCOPE defines each source task as a tuple of an MDP, trajectory count, behavior policy, and target policy, randomizing dynamics, reward mechanisms, horizons, data budgets, and policy-shift regimes so one network adapts in context across settings. To balance multi-family training, each family's squared error is normalized by a fixed positive scale $s_F$ (computed from training labels via a scaled median absolute deviation rule):

$$\mathcal{L}_{\mathrm{pre}}(\theta) := \sum_{F \in \mathcal{F}} w_F \, \mathbb{E}_{\Xi \sim \Pi_F} \mathbb{E}_{D_n \mid \Xi} \left[ \frac{(f_\theta(C_n) - J)^2}{s_F^2} \right]$$

Proposition 1 shows that the population minimizer is unique up to null sets and equals the conditional expectation $\mathbb{E}_{\mathrm{eff}}[J \mid C_n]$ under the scale-reweighted effective prior $\Pi_{\mathrm{eff}}$. Corollary 2 further establishes that if the test context marginal is absolutely continuous with respect to the effective pretraining context distribution and their conditional means agree, this Bayes-optimal predictor also minimizes test squared error—without needing to uniquely identify the underlying MDP.

**2. State-Action Context Encoding: compressing variable-length trajectories into structured statistics and action interactions**

Feeding raw variable-length trajectories directly into a generic Transformer is cumbersome and poorly aligned with querying arbitrary state-dependent target policies. Following PFN-RL, InCOPE deterministically summarizes the behavior log by state–action pair into a 25-dimensional numerical vector $\mathbf{x}_{sa}$ while retaining a smoothed empirical transition tensor $\widehat{P}$. The 25 features capture visit counts, empirical reward mean and standard deviation, target-policy probabilities, smoothed behavior-policy probabilities and clipped log importance ratios, initial-state probabilities, discount factor, empirical target-policy visitation weights and coverage/unobserved-mass indicators rolled forward in $\widehat{P}$, effective sample size, horizon encodings, and optional action attributes (such as 4-D fluid/vasopressor dose descriptors in Clinical). Behavior probabilities and transitions use fixed pseudocount smoothing:

$$\widehat{\pi}_b(a \mid s) := \frac{N_{sa} + 1/2}{\sum_{a'} N_{sa'} + A/2}, \qquad \widehat{P}(s' \mid s, a) := \frac{N_{sas'} + 1/(2S)}{N_{sa} + 1/2}$$

A shared two-layer MLP encodes each 25-D vector and adds an availability-indicator embedding into a 48-D hidden state, followed by two multi-head self-attention blocks across actions within each state. Attending across actions inside each state allows well-observed actions to inform rarely observed ones, while boolean padding masks handle variable state and action counts cleanly across batches.

**3. Policy-Conditioned Transition Propagation: coupling local statistics with multi-step empirical dynamics**

Independent state–action encoding or flat regression ignores how actions induce transitions to successor states whose future values determine cumulative return. InCOPE applies $L_S=2$ propagation blocks. Each block pools state–action vectors under the target policy $\pi_e(a \mid s)$ to form state representations, exchanges global information across states via multi-head state self-attention, and aggregates updated successor-state vectors through the smoothed empirical transition tensor $\widehat{P}(s' \mid s, a)$:

$$u_s^{(\ell)} = \sum_a \pi_e(a \mid s) h_{sa}^{(\ell)}, \quad \widetilde{u}^{(\ell)} = \operatorname{Attn}_{S,\ell}(u^{(\ell)}), \quad m_{sa}^{(\ell)} = \sum_{s'} \widehat{P}(s' \mid s, a)\widetilde{u}_{s'}^{(\ell)}$$

The learnable update $\Psi_\ell$ combines the retained state–action vector, an affine projection of the successor message, the updated current-state vector, and an MLP encoding of the horizon $H$ inside LayerNorm, gated by $g_\ell(H)=\mathbf{1}\{\ell < H\}$ so layers beyond the task horizon act as the identity. Rather than performing $H$ steps of scalar Bellman recursion, this hidden-vector propagation preserves per-pair representations while blending empirical transition structure with cross-state context to compensate for missing local observations.

**4. Scale-Adaptive Value Estimation: pooling over initial states and rescaling returns dynamically**

Because cumulative return magnitudes vary widely across tasks and domains, directly predicting an unscaled scalar risks poor extrapolation when reward scales shift. After $L_S$ propagation blocks, InCOPE averages the final state–action representations over actions under $\pi_e$ and over states under the known initial distribution $\rho_0$, passes the pooled vector through a two-layer MLP head $g_\theta$, and multiplies by a context-only scale factor $c(C_n)$:

$$f_\theta(C_n) := c(C_n) \, g_\theta\!\left(\sum_s \rho_0(s) \sum_a \pi_e(a \mid s) h_{sa}^{(L_S)}\right)$$

Here $c(C_n) = \max\left\{1, \left(\sum_{t=0}^{H-1}\gamma^t\right)\max_{s,a}(|\widehat{r}_{sa}| + \widehat{\sigma}_{sa})\right\}$ anchors the output magnitude using only the current log's reward scale and effective discounted horizon, requiring no ground-truth labels. This cleanly separates training-time family loss balancing ($s_F$) from inference-time return scaling ($c(C_n)$).

### Loss & Training
Models are trained with the empirical counterpart of Eq. (4) using 3,000 source-training queries and 600 source-validation queries per family across five independent replicates (with disjoint source MDP groups between training and validation). Both domain-specific specialists and the four-domain unified model share the exact same lightweight architecture: hidden dimension 48, 2 action-attention blocks, 2 propagation blocks, 4 attention heads, zero dropout, no positional embeddings, and 91,681 trainable parameters (with no domain identifier for the unified model). Optimization uses AdamW (peak learning rate $3\times 10^{-4}$, weight decay $10^{-3}$, gradient-norm clipping at 2), effective batch size 32 (four 8-query microbatches, one per family for the unified model), 1 epoch linear warmup followed by cosine decay to $3\times 10^{-5}$ over up to 48 epochs, and early stopping from epoch 8 (patience 8) selecting the lowest source-validation checkpoint.

## Key Experimental Results

### Main Results
Evaluation spans four structurally distinct finite tabular domains totaling 6,700 test queries across 5 separately generated test batches (using environment generators distinct from pretraining): GridWorld (stochastic navigation), Tumor (chemotherapy/radiotherapy treatment), Dispatch (vehicle-service supply–demand incentives), and semi-synthetic Clinical (51-state, 25-action aggregated ICU-Sepsis-v2 MDP built from real medical data). The table reports mean absolute error (MAE ± sample SD across 5 test batches, in original return units; lower is better):

| Method | GridWorld ($n=4$–$32$) | Tumor ($n=8$–$48$) | Dispatch ($n=4$–$24$) | Clinical ($n=24$–$160$) |
|--------|------------------------|--------------------|-----------------------|-------------------------|
| WPDIS | 1.519 ± 0.081 | 1.229 ± 0.062 | 0.566 ± 0.053 | 0.199 ± 0.008 |
| FQE | 0.982 ± 0.065 | 2.329 ± 0.030 | 13.248 ± 0.192 | 0.467 ± 0.008 |
| Tabular-MIS | 0.982 ± 0.065 | 2.293 ± 0.030 | 13.069 ± 0.199 | 0.461 ± 0.008 |
| MB-OPE | 0.953 ± 0.092 | 1.686 ± 0.042 | 1.368 ± 0.117 | 0.211 ± 0.017 |
| OPERA | 0.985 ± 0.068 | 2.279 ± 0.075 | 13.200 ± 0.200 | 0.482 ± 0.009 |
| DR-PPI | 0.990 ± 0.074 | 2.083 ± 0.044 | 8.578 ± 0.240 | 0.361 ± 0.008 |
| **InCOPE (specialist)** | **0.765 ± 0.065** | 0.682 ± 0.013 | **0.318 ± 0.004** | **0.065 ± 0.005** |
| **InCOPE (unified)** | 0.766 ± 0.059 | **0.510 ± 0.013** | 0.449 ± 0.007 | 0.087 ± 0.006 |

### Ablation Study
Controlled studies examine the pretraining prior (source rewards and policy breadth), current-task behavior logs, and estimator architecture (MAE ± sample SD across 5 training replicates; each panel uses its own shared 6,700-query test set):

| Config | GridWorld | Tumor | Dispatch | Clinical | Note |
|--------|-----------|-------|----------|----------|------|
| Source rewards: 100% original | **0.764 ± 0.040** | **0.660 ± 0.191** | **0.318 ± 0.070** | **0.0663 ± 0.0126** | Full domain reward prior |
| Source rewards: 50% original | 0.841 ± 0.042 | 1.468 ± 0.383 | 0.336 ± 0.118 | 0.0962 ± 0.0367 | Half replaced by Gaussian noise |
| Source rewards: 0% original | 1.679 ± 0.094 | 3.829 ± 0.106 | 1.718 ± 1.132 | 0.1387 ± 0.0022 | All randomized; sharp error spike |
| Source policy range: Broad | **0.769 ± 0.039** | **0.686 ± 0.192** | **0.321 ± 0.072** | **0.0652 ± 0.0107** | Original diverse policy generator |
| Source policy range: Narrow | 0.995 ± 0.043 | 1.380 ± 0.625 | 0.338 ± 0.083 | 0.0982 ± 0.0286 | Mixed with uniform policy |
| Current-task log: Full InCOPE | **0.785 ± 0.045** | **0.680 ± 0.190** | **0.323 ± 0.069** | **0.0718 ± 0.0185** | Uses full behavior log |
| Current-task log: Log-free InCOPE | 0.812 ± 0.034 | 1.134 ± 0.085 | 1.054 ± 0.056 | 0.0934 ± 0.0491 | Retrained without log-derived inputs |
| Full-input regression: Full InCOPE | **0.755 ± 0.040** | **0.659 ± 0.187** | **0.316 ± 0.073** | **0.0692 ± 0.0175** | Structured PFN estimator |
| Full-input regression: ExtraTrees | 1.036 ± 0.050 | 1.720 ± 0.220 | 0.750 ± 0.034 | 0.0917 ± 0.0188 | Lossless 98,228-D input vector |
| Full-input regression: RBF-SVR | 0.918 ± 0.005 | 4.624 ± 0.395 | 0.410 ± 0.022 | 0.1157 ± 0.0057 | Same source data & full inputs |
| Full-input regression: kNN | 1.220 ± 0.043 | 2.379 ± 0.086 | 1.281 ± 0.071 | 0.0777 ± 0.0118 | Same source data & full inputs |
| Full-input regression: Ridge | 1.900 ± 0.268 | 2.676 ± 1.097 | 0.517 ± 0.026 | 0.1852 ± 0.0373 | Same source data & full inputs |

### Key Findings
- **Strongest gains under scarce data and severe policy mismatch**: Domain specialists reduce MAE by 19.7% (GridWorld) to 67.1% (Clinical) relative to the best baseline in each domain, including outperforming MB-OPE despite sharing identical pooled empirical reward and smoothed transition estimates. InCOPE's relative advantage grows as trajectory count $n$ shrinks or policy mismatch $\alpha$ increases, with MB-OPE only approaching specialist accuracy at the largest Dispatch budget ($n=24$).
- **Unified cross-domain transfer with capacity trade-offs**: Without any domain identifier, the unified model beats all six baselines in all four domains, improves over the specialist on Tumor (0.510 vs. 0.682), and matches it on GridWorld, while trailing specialists on Dispatch (0.449 vs. 0.318) and Clinical (0.087 vs. 0.065).
- **Both prior content and current-task evidence matter**: Replacing source rewards with moment-matched Gaussian noise severely degrades test MAE across all domains (e.g., Tumor rises from 0.660 to 3.829), and narrowing source policy diversity also hurts accuracy. Conversely, removing behavior-log inputs (Log-free InCOPE) or using target-policy-only regressors consistently underperforms full InCOPE, confirming that InCOPE integrates current-task observations with learned prior knowledge rather than memorizing prior means.
- **Structured architecture beats matched-information regressors**: Even when Ridge, kNN, RBF-SVR, and ExtraTrees receive the exact same source supervision and a lossless 98,228-dimensional vectorization of InCOPE's complete preprocessed inputs, all four trail the 91.7K-parameter InCOPE in every domain, validating the inductive bias of action attention and policy-conditioned transition propagation.

## Highlights & Insights
- **First systematic PFN formulation for sequential OPE**: By pairing synthetic MDP priors with exact finite-horizon DP labels, InCOPE turns off-policy evaluation into amortized posterior-mean inference executed in a single forward pass by a compact 91.7K-parameter Transformer.
- **MDP structure embedded directly into message passing**: Rather than black-box regression on flattened tables, alternating target-policy pooling, cross-state self-attention, and empirical transition-weighted successor updates aligns the network's computation with how policies and dynamics jointly generate returns.
- **Clean two-scale decoupling**: Fixed per-family MAD scales $s_F$ stabilize multi-domain pretraining loss without leaking test information, while the label-free context scale $c(C_n)$ adapts output magnitudes at inference time—a reusable pattern for cross-domain numerical prediction and meta-RL.
- **Rigorous diagnostic controls**: Pairing MB-OPE (matched empirical model), retrained Log-free InCOPE, target-policy-only baselines, and 98,228-D full-input regressors cleanly isolates the distinct contributions of the prior, current-task data, and structured propagation.

## Limitations & Future Work
- **Restricted to small-to-medium finite tabular MDPs**: Context construction explicitly enumerates all state–action pairs and forms an $S \times A \times S$ empirical transition tensor (up to 51 states and 25 actions in Clinical), and assumes known $\rho_0$, $H$, and $\gamma$; scaling to continuous or high-dimensional state–action spaces remains open.
- **Sensitivity to task-prior coverage and unseen domains**: Prior ablations show clear degradation when source reward mechanisms or policy ranges misalign with test tasks, and zero-shot generalization of the unified model to completely unseen OOD domains is not evaluated.
- **Point estimates without uncertainty quantification**: Training with squared error yields only scalar return estimates, whereas high-stakes domains like clinical decision support often require confidence intervals or lower bounds.
- **Future directions**: Adopting a distributional prediction head (such as TabPFN's Riemann distribution) could provide calibrated posterior intervals alongside point estimates, while state abstraction or learned latent transition graphs could extend policy-conditioned propagation beyond tabular MDPs.

## Related Work & Insights
- **vs Classical single-task OPE (WPDIS / FQE / Tabular-MIS / MB-OPE / OPERA)**: Classical estimators require no cross-task prior and have well-understood asymptotic properties, but suffer from high variance or bias under small $n$ and large policy shift; InCOPE trades reliance on a synthetic task prior for substantial small-sample accuracy gains.
- **vs Auxiliary-rollout / generative OPE (OAT / STITCH-OPE / PERRY)**: Methods like STITCH-OPE and PERRY augment or calibrate evaluation via diffusion trajectory stitching or auxiliary rollouts (with PERRY also providing confidence intervals), whereas InCOPE amortizes cross-task knowledge directly into frozen parameters for single-pass point estimation.
- **vs PFNs in tabular, causal, and RL settings (TabPFN / CausalPFN / PFN-RL / ICR-RL)**: Prior PFNs target static tabular prediction, causal effect estimation, or in-context policy learning; InCOPE extends the paradigm to sequential evaluation of arbitrary state-dependent target policies by introducing explicit policy-weighted pooling and transition propagation.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly brings prior-data fitted networks to sequential off-policy evaluation with an MDP-aware policy-conditioned propagation architecture.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thorough evaluation across four distinct domains (including semi-synthetic ICU-Sepsis) against six OPE baselines plus strong prior, log-free, and full-input regression controls.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem formulation, restrained theoretical claims, and exceptionally detailed appendix reproducibility documentation.
- Value: ⭐⭐⭐⭐☆ Establishes a compelling amortized paradigm for small-sample, high-shift OPE; adding uncertainty quantification and non-tabular scaling would further broaden impact.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] A Unifying View of Coverage in Linear Off-Policy Evaluation](../../ICLR2026/reinforcement_learning/a_unifying_view_of_coverage_in_linear_off-policy_evaluation.md)
- [\[ICML 2025\] Log-Sum-Exponential Estimator for Off-Policy Evaluation and Learning](../../ICML2025/reinforcement_learning/log-sum-exponential_estimator_for_off-policy_evaluation_and_learning.md)
- [\[ICLR 2027\] Fine-Tuning on Self-Generated and Reward-Weighted Data: Learning Dynamics, Convergence Rates, and Benefits of Off-Policyness](fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg.md)
- [\[ICML 2025\] Demystifying the Paradox of Importance Sampling with an Estimated History-Dependent Behavior Policy in Off-Policy Evaluation](../../ICML2025/reinforcement_learning/demystifying_the_paradox_of_importance_sampling_with_an_estimated_history-depend.md)
- [\[ICML 2025\] The Impact of On-Policy Parallelized Data Collection on Deep Reinforcement Learning Networks](../../ICML2025/reinforcement_learning/the_impact_of_on-policy_parallelized_data_collection_on_deep_reinforcement_learn.md)

</div>

<!-- RELATED:END -->

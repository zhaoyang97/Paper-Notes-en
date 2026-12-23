---
title: >-
  [Paper Note] Learning Collective Dynamics with Differentiable Gaussian Representations
description: >-
  [ICLR 2027][Time Series][Differentiable Gaussian Dynamics] End-to-end learning of collective response distributions, contact-weighted aggregation, and feedback recurrence from aggregate counts, beating DeepAR-joint with at most one-fifth the parameters.
tags:
  - ICLR 2027
  - Time Series
  - Collective Dynamics
  - Differentiable Gaussian Representations
  - Probabilistic Forecasting
date: 2026-12-19
content_hash: d52926c3cd9eece9
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/time_series/learning_collective_dynamics_with_differentiable_gaussian_representations/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/time_series/learning_collective_dynamics_with_differentiable_gaussian_representations/) for clean math rendering, diagrams, and cross-venue search.

# Learning Collective Dynamics with Differentiable Gaussian Representations

**Conference**: ICLR 2027  
**arXiv**: [2609.28405](https://arxiv.org/abs/2609.28405)  
**OpenReview**: [https://openreview.net/forum?id=B6UlUJSvQo](https://openreview.net/forum?id=B6UlUJSvQo)  
**Code**: [https://github.com/OranAi-Ltd/oransim](https://github.com/OranAi-Ltd/oransim)  
**Area**: Time Series  
**Keywords**: collective dynamics, differentiable Gaussian representations, aggregate count forecasting, state-space feedback, probabilistic time series forecasting  
**Web**: [https://en.papernotes.org/ICLR2027/time_series/learning_collective_dynamics_with_differentiable_gaussian_representations/](https://en.papernotes.org/ICLR2027/time_series/learning_collective_dynamics_with_differentiable_gaussian_representations/)  

## TL;DR
This paper introduces Differentiable Gaussian Dynamics (DGD), which combines a learnable Gaussian mixture of latent response propensities, differentiable contact-behavior integration, and feedback recurrence to learn collective dynamics end to end from aggregate counts, outperforming DeepAR-joint in joint behavioral NLL and one-day behavioral-count MAE across four KuaiRand-Pure and Online Retail II windows with at most one-fifth of its parameters.

## Background & Motivation
Social-media interactions and retail transactions are collective outcomes shaped by heterogeneous individuals, unequal contact opportunities, and accumulated experience. In practice, analysts often observe only aggregate daily counts by cohort or unit, yet forecasting future collective responses from such summaries involves three tightly coupled challenges: response heterogeneity (nonlinear response probabilities mean populations with the same average propensity can exhibit different rates, so both between-type differences and within-type dispersion matter), contact-dependent observations (frequently reached participants dominate logged events, skewing observed behavior away from the underlying population), and experience-dependent dynamics (contacts and interactions accumulate into memory and fatigue that alter subsequent responses).

Existing modeling families address pieces of this puzzle without unifying them under end-to-end aggregate supervision. Mixed-logit choice models integrate over preference distributions to capture heterogeneity, but are typically static; aggregate hidden Markov models and neural count forecasters such as DeepAR or GRUs model temporal count sequences, yet lack an explicit latent propensity distribution coupled to contact intensity; differentiable agent-based simulators backpropagate aggregate errors through micro-level rollouts, at the cost of heavy individual-level simulation. Drawing on the representation-observation principle behind 3D Gaussian Splatting—where differentiable synthesis lets pixel errors optimize explicit Gaussian primitives—the authors transfer this paradigm into latent response-propensity space.

**Core idea: represent each cohort's heterogeneous response propensities as a learnable Gaussian mixture, integrate the product of contact intensity and conditional joint behavioral probabilities via reparameterized quadrature to synthesize observable aggregate counts, and advance memory, fatigue, response shifts, and arrival-error states through a feedback recurrence trained end to end from aggregate prediction errors.**

## Method

### Overall Architecture
DGD takes per-unit, per-cohort daily covariates, reference cohort sizes, activity effort, and historical aggregate behavioral-pattern counts, and outputs expected arrivals, conditional joint behavioral distributions given arrival, and expected behavioral totals. Each day forms a closed differentiable loop: the current state shifts every cohort's Gaussian mixture, reparameterized quadrature integrates contact intensity together with autoregressive multi-behavior probabilities to produce aggregate predictions, and a feedback recurrence updates the next-day state from either observed or predicted counts while backpropagation through time jointly trains the population, observation, and transition parameters.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Historical counts + covariates<br/>reference size + activity effort"] --> B["Gaussian Response Representation<br/>state shift & reparameterized nodes"]
    B --> C["Differentiable Contact-Behavior Aggregation<br/>node product quadrature for counts & patterns"]
    C --> D["Feedback Recurrence<br/>update response & arrival-error states"]
    D -->|next-day state| B
    C --> E["Dual-Branch Joint Training<br/>observed + expected feedback BPTT"]
    D -->|expected-feedback rollout| E
    E --> F["Expected arrivals / joint dist. / behavior counts"]
```

### Key Designs

**1. Gaussian Response Representation: capturing between- and within-type heterogeneity differentiably**

Point estimates omit within-cohort dispersion, while discrete support points lack continuous spread. DGD models each cohort's latent propensity $U\in\mathbb{R}^d$ with a $K$-component Gaussian mixture whose weights, base means, and lower-triangular Cholesky factors are shared across dates and shifted daily by the dynamic response shift $\delta_{g,t}$:

$$P_{g,t}(u)=\sum_{k=1}^{K}\pi_{gk}\mathcal{N}(u;\mu_{gk}+\delta_{g,t},\Sigma_{gk}), \quad \pi_g=\operatorname{softmax}(\omega_g), \quad \Sigma_{gk}=L_{gk}L_{gk}^{\top}$$

To obtain pathwise gradients from aggregate losses back to means and covariances, fixed standard-normal integration nodes are transformed via $u_{gkit}=\mu_{gk}+\delta_{g,t}+L_{gk}\epsilon_i$ (Gauss–Hermite quadrature for $d\in\{1,2\}$ and Sobol nodes for higher $d$). Compared with parameter-matched discrete mixtures, each Gaussian component's covariance interacts with exponential contact weighting to shift component means in the logged distribution by $\Sigma_{gk}\gamma$ (accounting for 26–37% of the total population-to-logged mean shift on trained models) and supplies type-specific latent correlations when $d\ge 2$.

**2. Differentiable Contact-Behavior Aggregation: coupling exposure bias and multi-behavior co-occurrence at one latent propensity**

Evaluating arrival volume and conditional behavior separately conflates logged behavior with population behavior whenever contact rates correlate with response propensity. DGD evaluates both at the same latent point $u$: per-person arrival intensity uses a clipped exponential-linear function combining baseline intercepts, covariates, common environment, unit offsets, and a shared arrival loading $\gamma$, while conditional multi-behavior probabilities follow an autoregressive logistic model with behavior loadings $\lambda_h$ (fixing $\lambda_1$ to the first unit vector for scale and sign identification) and a strictly lower-triangular within-arrival dependence matrix $\Psi$.

Multiplying arrival intensity by conditional pattern probability before summing over quadrature nodes yields expected arrivals, conditional joint pattern probabilities, and expected behavioral counts simultaneously:

$$\widehat{q}_{jgt}(y)=\frac{\sum_{k,i}\pi_{gk}w_i\,\ell_{jgt}(u_{gkit})\,p_\theta(y\mid u_{gkit},x_{jgt},s_t)}{\sum_{k,i}\pi_{gk}w_i\,\ell_{jgt}(u_{gkit})}$$

Positive weights preserve exact normalization and $0\le \widehat{Y}_h\le \widehat{N}$. Theoretically, daily pattern counts are sufficient statistics for the conditionally independent event-level likelihood (identical parameter gradients up to a parameter-independent combinatorial constant), unclipped exponential contact weighting preserves the Gaussian mixture family via exponential tilting, and the authors derive tight local probability and gradient quadrature error bounds alongside finite-horizon state propagation bounds.

**3. Feedback Recurrence: separating behavioral experience from arrival shocks**

DGD partitions the daily state into two interpretable groups. Response states—memory $m_{g,t}$, fatigue $f_{g,t}$, and propensity shift $\delta_{g,t}$—ingest each cohort's smoothed behavioral rate $v_{g,t}$ and contact dose $o_{g,t}$ and evolve via geometric carryover:

$$m_{g,t+1}=\rho_m m_{g,t}+(1-\rho_m)v_{g,t}, \quad f_{g,t+1}=\rho_f f_{g,t}+(1-\rho_f)(1-e^{-o_{g,t}}), \quad \delta_{g,t+1}=\rho_\delta \delta_{g,t}+B^{\top}(v_{g,t}-v_g^0)-f_{g,t+1}b_f$$

The saturating term $1-e^{-o_{g,t}}$ captures diminishing marginal fatigue under repeated exposure, while memory and fatigue both enter behavioral logits directly and translate the next-day propensity distribution through $\delta_{g,t+1}$. Arrival-error states—common environment $z_t$ and zero-centered unit deviations $c_{jt}$—follow an innovations state-space update using log-count discrepancies $\xi_{jt}=\log(1+\sum_g\widetilde{N}_{jgt})-\log(1+\sum_g\widehat{N}_{jgt})$, updating $z_{t+1}=\rho_z z_t+\kappa_z\bar{\xi}_t$ and centered unit offsets. This split lets arrival states absorb exogenous traffic shocks while response states track cross-day behavioral drift.

**4. Dual-Branch Joint Training: bridging teacher forcing and free-running forecasting**

Advancing the recurrence only with recorded counts during training creates exposure bias when forecasting must feed back predicted counts. At every training date, DGD runs both an observed-feedback branch (advancing the main trajectory with recorded counts) and an expected-feedback branch starting from the same day's state, stepping once with predicted counts under the forecast feature-freezing protocol, and scoring the next day's aggregate labels. Backpropagation through the full sequence lets same-day errors refine the population representation and observation readout while next-day errors train retention and feedback parameters.

### Loss & Training
Arrival counts use a negative-binomial working likelihood $\operatorname{NB}(N;\widehat{N},r)$ (with fixed dispersion $r=50$ in main experiments), and conditional pattern counts use a multinomial log-likelihood. Behavioral loss $\mathcal{L}_{B,t}$ is normalized by daily events and count loss $\mathcal{L}_{N,t}$ by daily unit-cohort cells, combined across both branches with a parameter-normalized regularizer:

$$\mathcal{L}(\theta)=\frac{1}{T}\left[\sum_{t=1}^{T}(\mathcal{L}_{B,t}+\alpha\mathcal{L}_{N,t})+\beta\sum_{t=1}^{T-1}\mathcal{L}_{t+1\mid t}^{\mathrm{free}}\right]+\lambda_R\mathcal{R}(\theta)$$

The regularizer applies $L_2$ decay to main coefficients and penalizes Cholesky diagonal scales departing from $\tau_0=0.45$ via $\phi(s)=s^2-2\log s-1$. Main real-data fits run in 64-bit PyTorch with $K=2$, $d=1$, and 7 Gauss–Hermite nodes per component using Adam (learning rate 0.025, gradient-norm clip 10, $\alpha=0.05$, $\beta=0.15$, $\lambda_R=0.001$), up to 600 epochs with patience 60 after epoch 100 across 10 seeds, with all validation selections sealed before test evaluation.

## Key Experimental Results

### Main Results
Evaluations span two KuaiRand-Pure windows—standard recommendation and random exposure (7 binary behaviors, 128 joint patterns)—and two Online Retail II annual windows (3 basket marks, 8 joint patterns), supplemented by five additional KuaiRand user buckets and four shifted Retail training cut-offs. The table below summarizes 10-seed mean one-day joint behavioral NLL and one-day behavioral-count MAE (lower is better for both):

| Model | Params (KuaiRand / Retail) | Standard NLL / MAE | Random NLL / MAE | Retail 2010 NLL / MAE | Retail 2011 NLL / MAE |
|-------|----------------------------|--------------------|------------------|-----------------------|-----------------------|
| **DGD** | **452 / 148** | **1.1309** / **6.24** | **0.6738** / **17.02** | **1.7355** / **4.71** | **1.7552** / **5.43** |
| DeepAR-joint | $\ge$2,370 / $\ge$950 | 1.3450 / 9.19 | 0.7895 / 29.58 | 1.8796 / 6.59 | 1.8500 / 6.50 |
| Full-projection GRU | 565 / 280 | 1.2248 / 22.90 | 0.8005 / 33.53 | 1.7527 / 5.44 | 1.7650 / 5.86 |
| Restricted-projection GRU | 561 / 276 | 1.2216 / 22.32 | 0.8032 / 32.91 | 1.7513 / 5.33 | 1.7658 / 5.62 |

DGD achieves significantly lower joint NLL than DeepAR-joint in all four windows (15.9% and 14.7% lower on KuaiRand; 7.7% and 5.1% lower on Retail) and beats both GRUs while using at most one-fifth of the smallest selected DeepAR-joint's parameters. Its one-day behavioral-count MAE is 16.5%–42.5% lower than DeepAR-joint across the four windows and beats every historical-distribution baseline at all six Retail training cut-offs (by 54.6% and 54.1% at the two original cut-offs).

### Ablation Study
The tables below summarize representation ablations under standard recommendation (top) and retrained recurrence ablations across random exposure and the controlled time-varying dynamics generator (bottom, all 10-seed means):

| Config (Standard Recommendation) | Joint NLL | Mean Brier | Cohort MAE (pp) | Pair MAE (pp) | Note |
|----------------------------------|-----------|------------|-----------------|---------------|------|
| DGD ($d=1$) | 1.1309 | 0.0688 | 4.34 | 0.436 | full model (1D 2-component Gaussian) |
| Fixed Gaussian | 1.2591 | 0.0761 | 6.30 | 0.839 | freezing distribution raises NLL (learning cuts it by 10.18%) |
| Point representation | 1.2471 | 0.0735 | 5.76 | 0.980 | removing within-cohort spread more than doubles pair MAE |
| Matched discrete ($d=1$) | 1.1422 | 0.0689 | 4.29 | 0.421 | matched params, higher seed variance ($\pm 0.0394$ vs $\pm 0.0170$) |
| Separated readout | 1.1426 | 0.0695 | 4.47 | 0.538 | independently fitted separated readout degrades pair co-occurrence |
| Gaussian ($d=2$) | **1.1158** | **0.0680** | **4.11** | **0.388** | selected by validation on Standard; beats $d=2$ discrete (1.1339) |

| Config (Recurrence Ablation) | Random Joint NLL | Random Arrival MAE | Random Behavior MAE | Controlled Joint KL | Controlled Oracle Arr. |
|------------------------------|------------------|--------------------|---------------------|---------------------|------------------------|
| Full recurrence | 0.6738 | 204.9 | 17.02 | 0.023 | 23.6 |
| Arrival-error only | 0.6563 | **183.1** | **16.19** | 0.221 | **21.1** |
| Response only | 0.6685 | 794.0 | 32.84 | **0.014** | 108.8 |
| No dynamics | 0.6608 | 781.7 | 33.81 | 0.278 | 107.8 |

### Key Findings
- **Learning the latent distribution and contact coupling drives real-data behavioral gains**: Learning the Gaussian representation reduces standard-recommendation joint NLL by 10.18% (1.2591 to 1.1309) and cuts pairwise co-occurrence error sharply relative to a point representation (0.980 pp to 0.436 pp). At $d=2$, the Gaussian mixture beats the parameter-matched discrete mixture in 33 of 35 seed-matched pairs across six user buckets.
- **Arrival-error and response states excel in distinct regimes**: Because response distributions are nearly stationary over the short real test windows, real-data recurrence gains come primarily from the arrival-error state (reducing random-exposure arrival MAE from 781.7 without dynamics to 183.1). Under a controlled generator with evolving responses, the response states cut joint KL from 0.221 to 0.023, 3–13x lower than historical baselines.
- **Strong extrapolation to unseen product attributes and prices**: In the controlled market-choice task, learning a 2D Gaussian mixture from aggregate purchase counts achieves test KL of 0.000371 (Gaussian generator) and 0.000471 (discrete generator), far outperforming fixed Gaussians (0.001098 / 0.002219), an attribute MLP (0.034 / 0.037), and point representations (0.062 / 0.064).
- **Robust quadrature precision**: At $K=2$, varying Gauss–Hermite node counts from 5 to 11 changes test NLL by at most 0.0004, and for $Q\ge 7$ the derived local probability and gradient bounds sit within 1–3x of actual quadrature errors against a high-order reference.

## Highlights & Insights
- **Translating differentiable Gaussian synthesis into population dynamics**: Rather than borrowing 3D Gaussian Splatting superficially, the paper isolates its core mathematical loop—explicit Gaussian components trained through a differentiable observation integral—and proves closure under exponential contact tilting so exposure bias and heterogeneity are coupled cleanly.
- **Transparent, well-scoped attribution of gains**: Retrained ablations explicitly separate what helps on real short-horizon logs (learned population distribution and arrival-error correction) from what helps under non-stationary behavioral drift (memory, fatigue, and response-shift states), avoiding inflated claims about every module.
- **Extreme parameter efficiency and broad transferability**: Fitting 148–452 parameters in 24–68 seconds on a single thread while beating much larger neural forecasters makes this "latent Gaussian mixture + contact-weighted quadrature + innovations recurrence" blueprint directly reusable in epidemiology count modeling, ad-frequency fatigue control, and macro retail demand forecasting.

## Limitations & Future Work
- **Weak identifiability of the latent distribution shape**: Wasserstein-2 recovery checks show that while aggregate counts reliably recover the predictive distribution, the exact fitted mixture geometry remains sensitive to initialization.
- **Exponential scaling in behavior count $H$**: Enumerating all $2^H$ joint patterns costs $O(KQ\,2^H H)$ per cell and day (128 patterns at $H=7$), requiring structured factorizations, low-rank approximations, or Monte Carlo estimators for dozens of simultaneous behaviors.
- **Fixed pre-defined cohorts and variance-accuracy trade-off**: Cohorts are partitioned heuristically prior to training (future work could learn soft feature-conditioned cohort assignments), and fixing negative-binomial dispersion at $r=50$ minimizes point-forecast MAE while underestimating count variance on KuaiRand (profile likelihood favors $r\approx 3$–$5$).

## Related Work & Insights
- **vs DeepAR / deep state-space forecasters**: DeepAR relies on recurrent hidden states to parameterize negative-binomial counts and joint-mark heads without an explicit latent population distribution or contact-response coupling; DGD achieves markedly better joint NLL and count MAE on short aggregate windows with a fraction of the parameters, though its structured readout is less flexible for unstructured high-dimensional signals.
- **vs mixed-logit choice models (BLP) and aggregate HMMs**: Mixed-logit models integrate over heterogeneous preferences but are typically static and omit contact-weighted logging bias, whereas aggregate HMMs track discrete latent transitions without continuous within-type spread or saturating fatigue. DGD unifies both in a single differentiable state-space framework.
- **vs differentiable agent-based simulators (GradABM / RecSim NG)**: Agent-based approaches simulate individual trajectories to match aggregate targets, incurring higher computational cost and gradient variance; DGD replaces individual sampling with deterministic quadrature over cohort distributions for fast, low-variance training, while foregoing explicit peer-to-peer network interactions.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Brings differentiable Gaussian representations and exponential-tilting quadrature to aggregate collective dynamics with solid mathematical grounding.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across two real-world domains, multiple user buckets and time cut-offs, 10-seed resampling intervals, and controlled dynamic and choice-extrapolation benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp notation, well-aligned theoretical appendices and numerical checks, and unusually candid scoping of where each component contributes.
- Value: ⭐⭐⭐⭐☆ Offers a compact, interpretable, and high-performing probabilistic baseline for aggregate time-series forecasting in recommender, retail, and social systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Gaussian Flow Dynamics: Simulation-Free Neural SDE Learning Beyond One-Time Marginals](gaussian_flow_dynamics_simulation-free_neural_sde_learning_beyond_one-time_margi.md)
- [\[ICLR 2027\] Learning Continuous Patient Trajectories from Electronic Health Records](learning_continuous_patient_trajectories_from_electronic_health_records.md)
- [\[ICLR 2026\] Learning Koopman Representations with Controllability Guarantees](../../ICLR2026/time_series/learning_koopman_representations_with_controllability_guarantees.md)
- [\[NeurIPS 2025\] IonCast: A Deep Learning Framework for Forecasting Ionospheric Dynamics](../../NeurIPS2025/time_series/ioncast_a_deep_learning_framework_for_forecasting_ionospheric_total_electron_con.md)
- [\[NeurIPS 2025\] Learning Time-Scale Invariant Population-Level Neural Representations](../../NeurIPS2025/time_series/learning_time-scale_invariant_population-level_neural_representations.md)

</div>

<!-- RELATED:END -->

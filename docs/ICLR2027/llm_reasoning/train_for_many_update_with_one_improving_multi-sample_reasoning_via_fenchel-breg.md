---
title: >-
  [Paper Note] Train for Many, Update with One: Improving Multi-Sample Reasoning via Fenchel-Bregman Posterior Learning
description: >-
  [ICLR 2027][LLM Reasoning][Multi-Sample Reasoning] Formulates finite-K posterior learning for multi-sample reasoning and solves it with one posterior draw per update via Fenchel duality and closed-form Bregman tracking (FBI), matching Direct-10 Pass@10 at 12.3% of its training time.
tags:
  - ICLR 2027
  - LLM Reasoning
  - Multi-Sample Reasoning
  - Variational Posterior Learning
  - Fenchel-Bregman
date: 2026-12-19
content_hash: 99d0916cd4452eef
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_reasoning/train_for_many_update_with_one_improving_multi-sample_reasoning_via_fenchel-breg/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_reasoning/train_for_many_update_with_one_improving_multi-sample_reasoning_via_fenchel-breg/) for clean math rendering, diagrams, and cross-venue search.

# Train for Many, Update with One: Improving Multi-Sample Reasoning via Fenchel-Bregman Posterior Learning

**Conference**: ICLR 2027  
**arXiv**: [2610.17735](https://arxiv.org/abs/2610.17735)  
**OpenReview**: [https://openreview.net/forum?id=Z046iwD4c6](https://openreview.net/forum?id=Z046iwD4c6)  
**Code**: [https://github.com/team-approx-bayes/Fenchel-Bregman](https://github.com/team-approx-bayes/Fenchel-Bregman)  
**Area**: Reasoning  
**Keywords**: Multi-Sample Reasoning, Variational Posterior Learning, Fenchel Duality, Bregman Tracking, IVON  
**Web**: [https://en.papernotes.org/ICLR2027/llm_reasoning/train_for_many_update_with_one_improving_multi-sample_reasoning_via_fenchel-breg/](https://en.papernotes.org/ICLR2027/llm_reasoning/train_for_many_update_with_one_improving_multi-sample_reasoning_via_fenchel-breg/)  

## TL;DR
This paper formulates finite-$K$ posterior learning to directly optimize multi-sample candidate coverage (Pass@$K$) and introduces an exact Fenchel reformulation paired with closed-form Bregman weight tracking (instantiated as FBI) that requires only one posterior draw per update, improving coverage across recursive and autoregressive reasoning tasks while using just 12.3% of the Direct-10 Monte Carlo baseline's training time per update.

## Background & Motivation
Complex reasoning problems often admit multiple solution paths where a single attempt can easily fail, making multi-sample reasoning—generating $K$ candidate solutions and measuring candidate coverage via Pass@$K$—a standard strategy for scaling test-time performance. Framing candidate generation at the level of solver parameters naturally suggests learning a posterior distribution $q_\phi(\theta)$ from which $K$ independent parameter draws instantiate $K$ solvers at inference. However, standard variational learning (such as vanilla IVON) minimizes the expected loss of an individual draw in isolation, whereas recent multi-sample training methods (such as Pass@$K$ Training, DMPO, and MMPO) optimize group-level objectives over a single deterministic model rather than a learned parameter distribution.

Directly aligning posterior training with $K$-candidate coverage runs into a steep computational wall. Minimizing the probability that all $K$ independent draws fail, $\mathbb{E}_x[\bar{F}_\phi(x)^K]$, via its unbiased Monte Carlo estimator (Direct-$K$) requires $K$ independent posterior draws and $K$ retained computation graphs per update, scaling wall-clock time, FLOPs, and memory linearly with $K$. Conversely, naively reusing a single draw collapses back to the individual-draw objective because a binary failure indicator satisfies $F(\theta,x)^K = F(\theta,x)$, erasing the multi-sample learning signal.

The authors observe that the gradient of the finite-$K$ objective is simply the individual-draw failure gradient scaled by a problem-specific weight $\lambda_x^\star = K\bar{F}_\phi(x)^{K-1}$; decoupling this weight from the posterior parameters allows an unbiased gradient estimate from a single draw once the weight is held fixed. **Core idea: apply an exact Fenchel reformulation to turn the $K$-draw all-fail objective into a saddle-point problem that supports one-draw posterior updates, track the dual problem weights in closed form via a Bregman update (an exponential moving average of observed failures) reusing the same draw, and instantiate the posterior step with IVON as Fenchel-Bregman IVON (FBI).**

## Method

### Overall Architecture
FBI learns a Gaussian posterior $q_\phi(\theta)$ over solver parameters so that $K$ independent parameter draws at inference maximize Pass@$K$ coverage, while cutting training draws per update from $K$ down to 1. At each step, the algorithm computes per-problem weights from stored failure estimates, draws a single parameter vector from the current posterior to evaluate a weighted loss and update the posterior via IVON, and reuses the exact same forward failure observations to refresh the per-problem failure estimates through a closed-form Bregman update.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Minibatch of problems + stored failure estimates"] --> B["Finite-K Posterior Learning Objective<br/>Form problem weights K·f^(K-1)"]
    B --> C["Fenchel Reformulation and One-Draw Update<br/>Draw one parameter vector for weighted gradient"]
    C --> D["Closed-Form Bregman Weight Tracking and IVON Instantiation<br/>IVON posterior step + EMA failure update reusing same draw"]
    D -->|Next iteration| A
    D -->|Inference: draw K independent parameter vectors| E["K-candidate pool and selection"]
```

### Key Designs

**1. Finite-$K$ Posterior Learning Objective: aligning training with the $K$-candidate all-fail probability**

Standard variational Bayes minimizes the expected single-draw failure rate, treating problems already solved by other candidates identically to problems that remain uncovered. To align training with Pass@$K$, the paper defines the single-draw binary failure indicator $F(\theta,x)\in\{0,1\}$ and its posterior mean failure probability $\bar{F}_\phi(x) = \mathbb{E}_{\theta\sim q_\phi}[F(\theta,x)]$. Under $K$ independent parameter draws from $q_\phi$, the probability that all $K$ candidates fail is $\bar{F}_\phi(x)^K$. Minimizing expected all-fail probability together with KL regularization toward a fixed reference prior $p_0(\theta)$ (to prevent collapse to a point estimate) yields:

$$\min_\phi \;\mathbb{E}_x\!\left[\bar{F}_\phi(x)^K\right] + \tau_{\mathrm{KL}} D_{\mathrm{KL}}(q_\phi \,\|\, p_0)$$

Differentiating the data term gives $\nabla_\phi \bar{F}_\phi(x)^K = K\bar{F}_\phi(x)^{K-1}\nabla_\phi \bar{F}_\phi(x)$. The multiplicative weight $\lambda_x^\star = K\bar{F}_\phi(x)^{K-1}$ has a direct interpretation: $\bar{F}_\phi(x)^{K-1}$ is the probability that the other $K-1$ candidates all fail. For $K\ge 2$, hard problems that remaining candidates are unlikely to solve automatically receive larger gradient weights, while problems already covered with high probability are downweighted; for $K=1$, the weight reduces to 1.

**2. Fenchel Reformulation and One-Draw Update: decoupling problem weights to remove the $K$-draw cost**

Direct Monte Carlo estimation via $\prod_{k=1}^K F(\theta_k, x)$ (Direct-$K$) is unbiased but requires $K$ independent posterior draws per update, whereas raising a single binary observation to the $K$-th power leaves it unchanged. Exploiting the exact Fenchel conjugate of the convex power function $r^K$ ($K\ge 2$, $r\in[0,1]$), the paper rewrites the objective as an equivalent saddle-point problem:

$$\min_\phi \max_{\lambda_x \in [0,K]} \;\mathbb{E}_x\!\left[\mathbb{E}_{\theta \sim q_\phi}[\lambda_x F(\theta,x)] - \psi_K(\lambda_x)\right] + \tau_{\mathrm{KL}} D_{\mathrm{KL}}(q_\phi \,\|\, p_0)$$

where $\psi_K(\lambda) = (K-1)(\lambda/K)^{K/(K-1)}$ is the Fenchel conjugate and its unique maximizer is precisely $\lambda_x^\star = K\bar{F}_\phi(x)^{K-1}$. Separating $\lambda_x$ and $\phi$ into distinct optimization variables means that when $\lambda_x$ is held fixed, the $\phi$-dependent data term is a standard linear weighted expectation. Consequently, a **single posterior draw** produces an unbiased gradient estimate for the fixed-weight subproblem, recovering the exact finite-$K$ data gradient whenever $\lambda_x = \lambda_x^\star$.

**3. Closed-Form Bregman Weight Tracking and IVON Instantiation: reusing the single draw to update dual weights**

Because $q_\phi$ evolves during training, the optimal weight $\lambda_x^\star$ drifts over time, and re-estimating $\bar{F}_\phi(x)$ with extra draws would negate the one-draw speedup. The paper updates each dual weight using a Bregman-proximal step generated by the conjugate potential $\psi_K$ (equivalently, mirror ascent with potential $\psi_K$). Because $\psi_K'(\lambda) = (\lambda/K)^{1/(K-1)}$ admits an explicit inverse, the proximal step solves in closed form to an exponential moving average (EMA) of observed failures:

$$\widehat{F}_{x,t+1} = \beta \widehat{F}_{x,t} + (1-\beta) F_t, \qquad \lambda_{x,t+1} = K \widehat{F}_{x,t+1}^{K-1}$$

with $\beta = 1/(1+\eta)\in(0,1)$. Thus, the running failure average is not an ad-hoc heuristic but the exact solution of the Bregman dual update. In practice, binary indicators are replaced by a bounded failure score $f(\theta,x)\in[0,1]$, and the posterior step is instantiated with IVON to learn a diagonal Gaussian $q_\phi(\theta)=\mathcal{N}(\mathbf{m}, \mathrm{diag}(\boldsymbol{\sigma}^2))$ (or with EVON for a structured block-diagonal Gaussian, yielding FBE): one draw $\theta_t \sim q_{\phi_t}$ both updates $q_\phi$ and supplies the failure observation for the next weight.

### Loss & Training
At step $t$, FBI computes detached problem weights $\lambda_{x,t} = K_{\mathrm{train}}\widehat{f}_{x,t}^{K_{\mathrm{train}}-1}$ before sampling $\theta_t \sim q_{\phi_t}$, then evaluates the fixed-weight minibatch data loss $\mathcal{L}_t^{\mathrm{data}}(\theta_t) = \frac{1}{|\mathcal{B}_t|}\sum_{x\in\mathcal{B}_t}\lambda_{x,t} f(\theta_t, x)$ (omitting the constant $\psi_K(\lambda_{x,t})$). Under IVON, the KL coefficient is $\tau_{\mathrm{KL}} = 1/\mathrm{ESS}$, and the product of effective sample size (ESS) and weight decay determines the precision of the zero-mean isotropic Gaussian prior; sensitivity sweeps vary ESS and weight decay inversely to keep the prior fixed.

Failure scores and gradient estimators are tailored to each solver family:
- **Recursive reasoning models (TRM / FPRM)**: A differentiable surrogate failure score $f = 1 - \exp(-\ell/T)$ is built from the per-problem nonnegative training loss $\ell$ (with temperature $T>0$), plus an unweighted auxiliary selector loss $\alpha_q \mathcal{L}_q$ for $q_{\mathrm{halt}}$ selection. Augmented views of the same source puzzle (e.g., Sudoku permutations) share one tracker key $\widehat{f}_x$, averaging in-batch observations before a single EMA update. IVON curvature uses a Price's-theorem estimator that reuses the scaled finite-$K$ gradient on most steps and computes a full-batch curvature anchor every 20 steps.
- **Autoregressive language models (Qwen3-4B-Base)**: A diagonal IVON posterior is placed over all actor parameters and trained on MATH7.5K for 300 steps ($K_{\mathrm{train}}=8$, learning rate 0.5, ESS $10^9$, batch size 32). Each step draws one parameter vector shared across 8 responses per prompt, scores binary correctness $r_j$ with Math-Verify, estimates policy gradients via REINFORCE Leave-One-Out (RLOO), and updates the EMA ($\beta=0.5$, initialized at $8^{-1/7}$) with observed failure $1 - \frac{1}{8}\sum_{j=1}^8 r_j$. Evaluation draws 16 independent parameter vectors, generating one response per vector (temperature 0.6, top-$p$ 0.95).

## Key Experimental Results

### Main Results
Across four recursive reasoning benchmarks, FBI (with the TRM backbone, averaged over three independent runs) achieves or ties the highest score in every metric column, improving both candidate coverage (Pass@$K$) and selected accuracy (Acc.):

| Method | Sudoku-Extreme Acc. | Sudoku-Extreme Pass@10 | Maze-Hard Acc. | Maze-Hard Pass@10 | ARC-AGI-1 Pass@1 / 2 / 100 | ARC-AGI-2 Pass@1 / 2 / 100 |
|--------|---------------------|------------------------|----------------|-------------------|----------------------------|----------------------------|
| HRM | 55.00 | - | 74.50 | - | - / 40.30 / - | - / 5.00 / - |
| FPRM | 94.33 | - | 86.60 | - | - / 47.50 / - | - / 6.20 / - |
| TRM | 87.28 | - | 87.00 | - | 40.00 / 44.38 / 59.50 | 5.00 / 7.50 / 11.53 |
| PTRM | 97.36 | 97.38 | 87.70 | 88.40 | 40.50 / 44.88 / 60.25 | 5.00 / 7.50 / 11.94 |
| W-PTRM | 98.83 | 98.84 | 87.50 | 89.80 | 40.37 / 45.25 / 61.25 | 5.00 / 7.08 / 10.69 |
| **FBI (Ours)** | **99.53** | **99.55** | **88.00** | **91.30** | **40.63 / 47.50 / 64.25** | **5.42 / 8.19 / 12.78** |

On five mathematical reasoning benchmarks with Qwen3-4B-Base (trained on MATH7.5K), FBI achieves the highest unweighted mean Pass@8 (60.44%) and widens its margin at larger candidate budgets (66.06% Pass@16, +1.90 percentage points over Pass@$K$ Training):

| Method | MATH500 | OlymMATH | AMC23 | AIME24 | AIME25 | Avg. Pass@8 | Avg. Pass@1 / 4 / 16 |
|--------|---------|----------|-------|--------|--------|-------------|----------------------|
| Base | 87.80 | 53.57 | 75.18 | 34.15 | 21.56 | 54.45 | 27.07 / 46.73 / 61.10 |
| GRPO | 90.17 | 61.96 | 79.07 | 27.96 | 24.95 | 56.82 | 41.89 / 52.23 / 61.41 |
| Pass@$K$ Training | **92.48** | 62.24 | 82.64 | 34.64 | 25.76 | 59.55 | 40.17 / 53.67 / 64.16 |
| DMPO | 91.37 | 61.45 | 84.68 | **34.65** | 25.84 | 59.60 | **43.01 / 55.03** / 63.28 |
| MaxRL | 91.23 | **62.26** | 83.07 | 28.08 | 30.21 | 58.97 | 42.43 / 54.38 / 62.71 |
| MMPO | 89.91 | 58.99 | 81.87 | 26.89 | 25.17 | 56.56 | 38.79 / 51.01 / 61.94 |
| **FBI (Ours)** | 91.64 | 60.68 | **85.20** | 31.00 | **33.70** | **60.44** | 40.22 / 54.52 / **66.06** |

### Ablation Study
On Maze-Hard (TRM backbone, $K_{\mathrm{train}}=10$, one-GPU RTX A6000 resource benchmark), the authors ablate training cost, problem-specific weighting, latent-space sampling, and Bayesian posterior families:

| Config / Method | Draws / Update | Time / Update (s) | FLOPs / Update ($10^{12}$) | Peak Mem (GB) | Maze-Hard Pass@10 (%) | Note |
|-----------------|----------------|-------------------|----------------------------|---------------|-----------------------|------|
| **FBI (Ours)** | 1 | **0.0692** | **0.427** | **0.611** | 91.3 | Full model (diagonal IVON) |
| Direct-10 | 10 | 0.5614 | 4.087 | 3.707 | ~91.0 | Unbiased 10-draw estimator; 8.1x slower than FBI |
| Latent-space Direct-10 | 10 (latent) | 0.1434 | 4.067 | 2.595 | 88.8 | Shared weights + latent noise; -2.5 pt vs FBI |
| FBI w/ minibatch-mean weight | 1 | - | - | - | 90.7 | Removing per-problem weight differences drops Pass@10 by 0.6 pt |
| IVON ($K_{\mathrm{train}}=1$) | 1 | - | - | - | 90.8 | Single-draw variational training (Acc. 86.7% vs FBI 88.0%) |
| EVON ($K_{\mathrm{train}}=1$) | 1 | - | - | - | 91.1 | Structured Gaussian posterior, single-draw training |
| **FBE (FB + EVON)** | 1 | - | - | - | **92.7** | Applying FB to structured posterior adds +1.6 pt coverage |

### Key Findings
- **Diagonal alignment between $K_{\mathrm{train}}$ and evaluation budget $K$**: Sweeping $K_{\mathrm{train}}\in\{1,2,5,10\}$ on Maze-Hard produces a clear diagonal pattern where matching $K_{\mathrm{train}}=K$ attains the highest reported Pass@$K$ at each budget. Raising $K_{\mathrm{train}}$ from 1 to 10 increases Pass@10 from 90.8% to 91.3% while leaving Pass@1 nearly unchanged (87.8% to 87.7%).
- **Problem-specific weighting matters most at higher $K$**: Replacing per-problem weights with their minibatch mean (preserving average scale) lowers Pass@1 by only 0.2 percentage points, but reduces Pass@5 and Pass@10 by 0.6 percentage points each.
- **Stronger conditional recovery after first-candidate failures**: On a fixed Maze-Hard seed, when the first candidate fails, FBI recovers an exact solution among candidates 2–10 in 32.5% of cases (40/123), compared to 27.2% for Direct-10, 22.1% for W-PTRM, and 11.5% for PTRM, while cutting the repeated-output rate to 56.9% (versus 64.0%–87.8% for baselines).
- **Generalization across backbones and posterior families**: With the FPRM backbone on Maze-Hard, FBI reaches 94.80% Pass@10 (vs. 88.70% for W-FPRM). With EVON's structured Gaussian posterior (FBE), Pass@10 climbs further to 92.7%, outperforming LA and SWAG.
- **Clean unimodal hyperparameter sensitivity**: On Maze-Hard, both selected accuracy (88.1%) and Pass@10 (91.7%) peak cleanly at $\beta=0.9$ (over $\beta\in\{0, 0.9, 0.99, 0.999\}$) and relative KL strength 2 (over $\{0.25, \dots, 4\}$).

## Highlights & Insights
- **Turning a compositional multi-sample objective into a one-draw primal-dual update**: By deriving the exact Fenchel conjugate of $r^K$ and its $\psi_K$-generated Bregman mirror-ascent step, the paper proves that EMA failure tracking plus power reweighting is a principled closed-form dual update rather than an ad-hoc heuristic.
- **The "aha" moment is dual reuse of a single parameter draw**: One draw $\theta_t \sim q_{\phi_t}$ simultaneously provides an unbiased fixed-weight posterior gradient and feeds the observed failure back into the Bregman tracker to prepare $\lambda_{x,t+1}$, preserving the finite-$K$ signal at essentially single-draw cost.
- **Directly transferable to other compositional objectives and variational optimizers**: Any convex composition of per-problem expected failure rates (such as multi-moment or risk-sensitive objectives) can leverage the same Fenchel-Bregman decoupling to avoid nested Monte Carlo sampling, and the framework is agnostic to the underlying variational optimizer, as demonstrated by FBE with EVON.

## Limitations & Future Work
- **Surrogate mismatch and tracking lag**: As the authors note, continuous surrogate failure scores $f=1-\exp(-\ell/T)$ may not calibrate perfectly to exact binary failure, and stochastic gradient noise or rapid posterior drift can degrade EMA tracking; calibrated surrogates and variance-reduced or predictive trackers are natural next steps.
- **Gap between coverage and selection, and Pass@1 trade-off**: On Maze-Hard, selected accuracy (88.00% for FBI; 87.3% for FBE) still trails Pass@10 (91.30%; 92.7%), indicating that selectors miss some valid candidates. On math reasoning, FBI's Pass@1 (40.22%) lags DMPO (43.01%), reflecting its specialization toward multi-sample coverage.
- **Per-problem state storage**: Maintaining a scalar $\widehat{f}_x$ per training problem (or source ID) assumes repeated visits to a finite training set; extending to streaming or unseen synthetic problems will require amortized failure estimators, alongside selector-aware training and correlated candidate pools.

## Related Work & Insights
- **vs Pass@$K$ Training / DMPO / MaxRL / MMPO**: These methods train a single deterministic language model with group-level RL advantages or distribution-matching losses, relying solely on decoding stochasticity. FBI instead learns a posterior distribution over solver parameters, yielding stronger Pass@8 and Pass@16 scaling at the cost of slightly lower Pass@1 than DMPO.
- **vs PTRM / W-PTRM / GRAM**: PTRM and GRAM inject noise into latent reasoning states under fixed weights, while W-PTRM applies fixed isotropic Gaussian perturbations. FBI learns both posterior means and per-parameter sampling scales end to end, adapting perturbation geometry to the task and significantly raising post-failure recovery.
- **vs Direct-$K$ and vanilla IVON/EVON**: Compared to single-draw IVON and EVON, FBI and FBE explicitly optimize finite-$K$ candidate coverage; compared to Direct-$K$, FBI achieves comparable or slightly better Pass@10 using 12.3% of the wall-clock time, 10.4% of the FLOPs, and 16.5% of the peak GPU memory per update.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly combines Fenchel duality and closed-form Bregman tracking to make finite-$K$ variational posterior learning practical with one draw per update.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers both recursive reasoning (4 benchmarks, 2 backbones) and autoregressive LLM math reasoning (5 benchmarks, 5 strong baselines), backed by resource profiling, posterior comparisons, and targeted ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear progression from finite-$K$ intuition to Fenchel-Bregman derivations, with concise main text and complete proofs and implementation details in the appendix.
- Value: ⭐⭐⭐⭐☆ Offers a practical, open-source Bayesian optimization paradigm for test-time multi-sample scaling that transfers across variational optimizers; pairing it with selector-aware training and larger LLMs would further broaden its impact.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Multi-Token Prediction and Alternative Tokenization Improve Learning Latent Multi-Hop Graph Search at Scale](multi-token_prediction_and_alternative_tokenization_improve_learning_latent_mult.md)
- [\[NeurIPS 2025\] Many LLMs Are More Utilitarian Than One](../../NeurIPS2025/llm_reasoning/many_llms_are_more_utilitarian_than_one.md)
- [\[ICLR 2027\] Learning to Reason from Reference Samples Alone: Reinforced Adversarial Learning for Modern LLM Post-Training](learning_to_reason_from_reference_samples_alone_reinforced_adversarial_learning_.md)
- [\[ICLR 2027\] LaDi-RL: Latent Diffusion Reasoning Prevents Diversity Collapse in Reinforcement Learning](ladi-rl_latent_diffusion_reasoning_prevents_diversity_collapse_in_reinforcement_.md)
- [\[ICLR 2027\] When Updating Stops Being Learning: Rethinking LLM Self-Evolution via learnable information gain](when_updating_stops_being_learning_rethinking_llm_self-evolution_via_learnable_i.md)

</div>

<!-- RELATED:END -->

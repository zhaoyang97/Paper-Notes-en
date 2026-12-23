---
title: >-
  [Paper Note] Neural Bayesian Filtering
description: >-
  [NeurIPS 2026][Multimodal VLM][Neural Bayesian Filtering] Neural Bayesian Filtering (NBF) represents belief states as compact distribution embeddings and sequentially updates them by drawing fresh particles from a conditional flow-matching generator, propagating and reweighting them via physical dynamics, and re-embedding the weighted set, effectively eliminating particle impoverishment while enabling zero-shot generalization to unseen dynamics.
tags:
  - "NeurIPS 2026"
  - "Multimodal VLM"
  - "Neural Bayesian Filtering"
  - "Generative Distribution Embeddings"
  - "Flow Matching"
  - "Particle Filtering"
  - "Zero-Shot Generalization"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/neural_bayesian_filtering/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/neural_bayesian_filtering/) for clean math rendering, diagrams, and cross-venue search.

# Neural Bayesian Filtering

**Conference**: NeurIPS 2026  
**arXiv**: [2510.03614](https://arxiv.org/abs/2510.03614)  
**Area**: Multimodal VLM  
**Keywords**: Neural Bayesian Filtering, Generative Distribution Embeddings, Flow Matching, Particle Filtering, Zero-Shot Generalization  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/neural_bayesian_filtering/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/neural_bayesian_filtering/)  

## TL;DR
Neural Bayesian Filtering (NBF) represents belief states as compact distribution embeddings and sequentially updates them by drawing fresh particles from a conditional flow-matching generator, propagating and reweighting them via physical dynamics, and re-embedding the weighted set, effectively eliminating particle impoverishment while enabling zero-shot generalization to unseen dynamics.

## Background & Motivation
Tracking the temporal evolution of probability distributions (belief states) under partial observability is central to sequential decision-making, robotics, and physical state estimation. In complex real-world environments, true belief states frequently exhibit high-dimensional continuous state spaces, strong multimodality, and non-Gaussian geometry. Classical Bayesian filtering techniques struggle at this boundary: parametric filters such as the Kalman filter and Ensemble Kalman Filter (EnKF) scale gracefully with state dimension but strictly enforce unimodal Gaussian posteriors, failing catastrophically under multimodal or annular observations. Conversely, non-parametric sample-based methods like Particle Filters (PF) can theoretically represent arbitrary distributions, but the required particle count grows exponentially with state dimension, and sequential importance resampling rapidly consolidates weights onto a few ancestral particles, leading to severe particle impoverishment and loss of distributional support.

Recent developments in Generative Distribution Embeddings (GDEs) show that learned permutation-invariant set encoders coupled with conditional generative models can compress complex distribution families into compact vector embeddings serving as predictive sufficient statistics. However, GDEs remain purely static distribution models lacking any sequential update mechanism. Existing learned filtering approaches (such as Differentiable Particle Filters or recurrent state-space models) typically bake system transitions and observation likelihoods directly into neural network parameters, which destroys the zero-shot adaptability characteristic of classical Bayesian filters that evaluate physics models on the fly.

The core tension is: how can a filter faithfully represent high-dimensional, multimodal, and non-Gaussian posteriors without suffering from particle filter impoverishment, while retaining the zero-shot generalization of classical Bayesian filters across diverse dynamics and observation regimes? This paper resolves this tension by decoupling distribution representation from mechanical simulation. **Core idea: represent belief states as continuous flow-matching embeddings, sample fresh unbiased particles at every step, evaluate physical transitions and observation likelihoods purely through simulation and weighting on those particles, and re-encode the weighted set with a set transformer, thereby completely eliminating ancestral pedigree collapse while keeping system dynamics entirely external to the neural network weights.**

## Method

### Overall Architecture
Neural Bayesian Filtering (NBF) establishes a closed-loop sequential recursive filtering cycle. The complete filtering step comprises four interconnected phases: decoding fresh unbiased particles from the current belief embedding, propagating particles forward through the system dynamics or proposal kernel (forecast step), computing importance weights from the newly arrived observation likelihood (analysis/correction step), and re-compressing the weighted particle set into an updated belief embedding using a set transformer encoder.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prior Belief Embedding θt"] --> B["Conditional Flow Matching<br/>Sample Fresh IID Particles"]
    B --> C["Dynamics Propagation & Proposal<br/>Forward Simulate Transitions"]
    C --> D["Observation Likelihood Weighting<br/>Compute Importance Weights"]
    D --> E["Set Transformer Encoder<br/>Weighted Invariant Aggregation"]
    E --> F["Updated Belief Embedding θt+1"]
    D -.-> G["Self-Normalized Posterior Expectation"]
```

Given the fixed-dimensional belief embedding $\theta_t$ from the preceding step and a newly received observation $y_{t+1}$, NBF first draws $n$ independent and identically distributed particles $x_{1:n}$ from the conditional flow-matching generator $\mathcal{G}_\psi(\theta_t)$. Next, each particle is simulated forward through the system transition model $T$ or proposal kernel $\tilde{T}$, yielding propagated particles $x'_{1:n}$. The system then evaluates the observation model $\mathcal{Y}(y_{t+1} \mid x_i, x'_i)$ to assign an importance weight $w_i$ to each particle. Finally, the weighted particle set $S_{t+1} = (x'_{1:n}, w_{1:n})$ is processed by the multi-round Induced Set Attention Block encoder $\mathcal{E}_\phi$ to produce the next-step belief embedding $\theta_{t+1}$. Because particles are regenerated from scratch at every step, historical particles are entirely discarded, preventing any cumulative ancestral collapse.

### Key Designs

**1. Generate-Propagate-Weight-Embed Cycle: Mitigating Impoverishment and Preserving Dynamics Modularity**
In conventional sequential Monte Carlo, repeated resampling over multiple time steps concentrates probability mass onto a dwindling subset of surviving ancestral particles, rapidly degrading sample diversity. NBF replaces the discrete resampling of surviving particles with a continuous generative cycle: "Generate $\rightarrow$ Propagate $\rightarrow$ Weight $\rightarrow$ Embed". In each update, particles are propagated through a proposal kernel $\tilde{T}(x' \mid x, y)$ and assigned importance weights:
$$W(x, x') \stackrel{\mathrm{def}}{=} \frac{T(x' \mid x, \pi)\,\mathcal{Y}(y \mid x, x')}{\tilde{T}(x' \mid x, y)}$$
Under the standard bootstrap kernel ($\tilde{T} = T$), the weight simplifies directly to the observation likelihood $W = \mathcal{Y}(y \mid x, x')$. Critically, the system transition kernel $T$ and observation model $\mathcal{Y}$ enter exclusively during the propagation and weighting stages. The neural network parameters ($\phi$ and $\psi$) do not take dynamics parameters as inputs and never fit specific physical trajectories. Consequently, NBF generalizes zero-shot to held-out dynamics and observation models without requiring any fine-tuning, provided the induced beliefs remain within the family represented by the trained embedding.

**2. Weighted Permutation-Invariant Set Transformer Encoder: Cardinality-Invariant Sufficient Statistic Compression**
To ensure that the fixed-length vector $\theta \in \mathbb{R}^{d_{\text{emb}}}$ acts as an asymptotically predictive sufficient statistic for the empirical distribution, the encoder $\mathcal{E}_\phi$ must be strictly permutation-invariant and independent of particle set cardinality. NBF employs a multi-round Set Transformer constructed from Induced Set Attention Blocks (ISAB). Each particle's input feature concatenates its state vector with its weight representation: in pursuit-evasion, the scalar weight is passed as a max-shifted log-likelihood (floored at $-30$ nats); in Lorenz-96, it receives the full standardized residual vector $(y_j - x'_{i, j})/\sigma_{\text{obs}}$ at observed sites. By leveraging $M$ learnable inducing points, ISAB achieves global cross-particle attention at $\mathcal{O}(nM)$ computational complexity. The pooled representation is concatenated into subsequent rounds, producing a compact embedding $\theta$ that remains numerically stable even when the test-time particle budget $n$ is scaled up.

**3. Conditional Flow Matching Generator with Realized-State Supervision: Continuous Transport and Self-Consistent Training**
To enable expressive sampling alongside exact posterior density evaluation, NBF utilizes Conditional Flow Matching (CFM). The velocity field network $v_\psi(z_\tau, \tau; \theta)$, conditioned on continuous integration time $\tau \in [0, 1]$, intermediate latent state $z_\tau$, and belief embedding $\theta$, learns to transport a standard Gaussian base density $p(z) = \mathcal{N}(0, I)$ to the target belief distribution $b_\theta(x)$. Sampling integrates the ODE using a 10-step midpoint solver, whereas density evaluation integrates the divergence along backward Euler trajectories. Crucially, during training, NBF circumvents the requirement of having explicit ground-truth belief samples. The model trains directly on the particle sets produced by NBF's own rollouts and is supervised solely against the single realized physical state $x^{(t)}$ emitted by the environment. By Proposition 4.1 (the realized-state objective decomposition), this cross-entropy objective's excess loss is provably equal to the expected KL divergence between the true set posterior and the model distribution, guaranteeing principled convergence.

### A Worked Example
Consider a single filtering step in the pursuit-evasion domain tracking $k=3$ evaders:
1. **Generation**: Given a 128-dimensional belief embedding $\theta_t$, the flow-matching model draws $n=2048$ latent samples from $\mathcal{N}(0, I)$ in $\mathbb{R}^6$ (joint 2D coordinates for 3 evaders) and integrates 10 midpoint steps across $\tau \in [0, 1]$, producing 2048 candidate state particles.
2. **Propagation**: Using the evaders' stochastic heading policies and arena obstacle clipping, each candidate state is simulated forward one physical step, yielding candidate successor particles $x'_{1:n}$.
3. **Weighting**: The stationary range sensor provides 3 unlabeled scalar distance readings $y_{t+1} \in \mathbb{R}^3$. Because the readings are shuffled, the likelihood sums over all $3! = 6$ possible permutations of range-to-evader assignments. Particles consistent with the observed distances receive high weights $w_i$, while inconsistent particles receive near-zero weights.
4. **Re-Embedding**: The 2048 weighted particles are passed through the 3-round ISAB encoder (with 32 inducing points), outputting the new embedding $\theta_{t+1}$. The 2048 particles are immediately discarded, and fresh particles are drawn from $\theta_{t+1}$ in the next time step.

### Loss & Training
NBF is trained end-to-end on rollouts generated under its current model parameters. Each training cycle simulates 64 episodes of length $t_{\text{max}}=20$. At each step, NBF samples particles from the previous embedding, propagates and weights them to form set $S_t$, and scores the flow-matching objective against the single realized state $x^{(t)}$:
$$\mathcal{L}(\phi, \psi) = \mathbb{E}\left[ \frac{1}{t_{\text{max}} + 1} \sum_{t=0}^{t_{\text{max}}} \| v_\psi(z_\tau, \tau; \mathcal{E}_\phi(S_t)) - (x^{(t)} - z) \|^2 \right]$$
where $z \sim \mathcal{N}(0, I)$, $\tau \sim \mathcal{U}[0, 1]$, and $z_\tau = (1-\tau)z + \tau x^{(t)}$. Gradients are not backpropagated through rollout transitions; sets are treated as constant inputs. Optimization utilizes AdamW with a peak learning rate of $10^{-4}$, a 5,000-step linear warmup, cosine decay to $10^{-6}$, and gradient clipping norm 1.0, training for 100k steps.

## Quantitative Experimental Results

### Main Benchmarks
NBF was evaluated on two challenging state-estimation benchmarks: the chaotic Lorenz-96 system (up to 40 continuous non-Gaussian dimensions) and the pursuit-evasion domain (multimodal annular posteriors under unlabelled range measurements). Evaluation includes Negative Log-Likelihood (NLL), Root Mean Squared Error (RMSE), Continuous Ranked Probability Score (CRPS), and per-step runtime in milliseconds.

Table 1 reports tracking accuracy on Lorenz-96 at the held-out forcing parameter $F=8$.

| Method | Particles / Members | K=20 NLL | K=20 RMSE | K=20 CRPS | K=20 Time (ms) | K=40 NLL | K=40 RMSE | K=40 CRPS | K=40 Time (ms) |
|---|---|---|---|---|---|---|---|---|---|
| **NBF (Ours)** | 1024 | 23.4 | 0.965 | 0.524 | 3.6 | 53.6 | 1.060 | 0.564 | 4.0 |
| **NBF (Ours)** | 4096 | **23.1** | 0.943 | 0.513 | 11.0 | **52.6** | **1.029** | **0.549** | 11.8 |
| PF-Reg | 131072 | — | **0.877** | **0.489** | 9.4 | — | 4.332 | 3.286 | 20.9 |
| EnKF | 100 | 31.7 | 1.484 | 0.770 | **0.01** | 63.1 | 1.506 | 0.764 | **0.01** |

Table 2 evaluates in-distribution multimodal tracking in pursuit-evasion across varying numbers of evaders $k \in \{1, 3, 5\}$.

| Method | Particles / Members | k=1 NLL | k=1 CRPS | k=1 Time (ms) | k=3 NLL | k=3 CRPS | k=3 Time (ms) | k=5 NLL | k=5 CRPS | k=5 Time (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| **NBF (Ours)** | 512 | -0.01 | 1.285 | 0.44 | 11.6 | 1.087 | 1.6 | 22.0 | 0.937 | 2.2 |
| **NBF (Ours)** | 2048 | **-0.07** | 1.280 | 1.6 | **10.5** | 1.070 | 4.5 | **20.3** | 0.926 | 5.8 |
| PF | 32768 | — | **1.090** | 0.071 | — | 1.698 | 0.23 | — | 1.685 | 0.49 |
| PF-Reg | 32768 | — | 1.157 | 0.091 | — | 1.678 | 0.28 | — | 1.698 | 0.61 |
| EnKF | 100 | 5.25 | 1.500 | **0.008** | 15.0 | **1.025** | **0.008** | 31.1 | **0.897** | **0.009** |
| GMF | 64 | 26.8 | 1.697 | 0.12 | 958.6 | 1.320 | 0.18 | 3703.4 | 1.199 | 0.30 |

### Ablation & Mechanism Study
To isolate the exact mechanism preventing dimensional collapse, the table below compares evaluating NBF's intermediate propagated particles as a classical weighted draw versus evaluating them after the embed-and-regenerate step ($n=2048, \sigma=0.02$).

| Evaluation Scheme | Evader Count | CRPS | 50% Coverage (cov50) | 90% Coverage (cov90) | Effective Sample Size (ESS/n) | Description |
|---|---|---|---|---|---|---|
| Weighted Draw | $k=1$ | 1.266 ± 0.020 | 0.47 | 0.87 | 0.129 | Effective sample size is healthy; both reads perform similarly |
| Embed-and-Regenerate (NBF) | $k=1$ | 1.284 ± 0.020 | 0.55 | 0.93 | 0.129 | Calibrated coverage closely matches theoretical quantiles |
| Weighted Draw | $k=5$ | 1.833 ± 0.012 | 0.02 | 0.04 | 0.001 | Severe impoverishment; ESS collapses to ~2 particles, destroying coverage |
| Embed-and-Regenerate (NBF) | $k=5$ | **0.924 ± 0.007** | **0.60** | **0.97** | 0.001 | Regeneration restores a fully calibrated continuous belief state |

### Key Findings
- **Graceful High-Dimensional Scaling**: While regularized particle filters achieve lower error in low dimensions ($K=20$), their effective sample size collapses at $K=40$, causing RMSE to explode to 4.332 even with 131,072 particles. In contrast, NBF maintains an RMSE of 1.029 with only 4,096 particles, outperforming the tuned EnKF (1.506) without suffering dimensional degeneracy.
- **Superior Representation of Multimodal Beliefs**: In pursuit-evasion, the unlabelled distance measurements create annular ambiguity. The unimodal Gaussian EnKF places substantial probability density inside the hollow center, resulting in poor NLL (31.1 at $k=5$). NBF directly places mass along the annular manifold, achieving an NLL of 20.3. Gaussian Mixture Filters (GMF) suffer combinatorial explosion, yielding an uncalibrated NLL of 3703.4.
- **Robust Zero-Shot Generalization**: Testing on held-out Lorenz forcing $F=8$ (interpolating between training regimes $[5, 7]$ and $[9, 11]$) reveals that NBF's error tracks the smooth physical curve across regimes. In pursuit-evasion, NBF successfully tracks evaders under 3 out of 4 held-out policies, outperforming particle filters at $k=5$.

## Strengths & Insights
- **Decoupling Elimination of Pedigree Collapse**: By converting weighted discrete particles into a continuous generative distribution at every step, NBF breaks the ancestral pedigree chain, completely neutralizing long-term particle impoverishment.
- **Zero-Shot Transfer via Externalized Physics**: Restricting the neural network to distribution encoding and flow generation allows transition dynamics and observation models to remain black-box simulators, preserving the zero-shot adaptability of classical filtering.
- **Self-Consistent Training without Ground-Truth Beliefs**: NBF proves both theoretically and empirically that supervising a conditional flow-matching model on realized physical states strictly minimizes the expected cross-entropy to the true Bayesian posterior.

## Limitations & Future Work
- **Inference Runtime vs. Linear Estimators**: At 2–11 ms per step on an L40S GPU, NBF is orders of magnitude faster than GMF but slower than EnKF (0.01 ms), which may limit deployments in ultra-high-frequency embedded control loops.
- **Sensitivity to Out-of-Distribution Likelihood Residuals**: When observation noise is much lower than the training range (e.g. $\sigma_{\text{obs}} < 0.5$ in Lorenz-96), the normalized residuals exceed the encoder's training support, leading to degraded tracking accuracy.
- **Requirement of Known System Equations**: NBF requires that transition dynamics $T$ and observation models $\mathcal{Y}$ can be evaluated or sampled, meaning it cannot be deployed directly on fully unknown physical systems without an external simulator or learned model.

## Related Work & Comparisons
- **vs. Ensemble Kalman Filter (EnKF)**: EnKF is extremely fast and effective for high-dimensional unimodal estimation, but its Gaussian assumption fails in multimodal settings; NBF achieves comparable dimension scaling while accurately capturing complex multimodal manifolds and providing native density evaluation.
- **vs. Differentiable Particle Filters (DPF)**: DPF models transition dynamics internally within neural weights, binding the network to specific systems; NBF evaluates transitions externally, preserving zero-shot generalization across dynamics.
- **vs. Generative Distribution Embeddings (GDE)**: GDE establishes static distribution embeddings but lacks sequential Bayesian propagation; NBF provides the missing temporal update mechanism to support sequential filtering and estimation.

## Score
- Novelty: ⭐⭐⭐⭐⭐ Elegant integration of flow-matching distribution embeddings with sequential Bayesian filtering that overcomes classical particle impoverishment.
- Experimental Quality: ⭐⭐⭐⭐⭐ Comprehensive evaluation across high-dimensional chaotic dynamics and multimodal tracking with rigorous theoretical consistency proofs.
- Writing Quality: ⭐⭐⭐⭐⭐ Mathematically rigorous, clearly motivated, and structured with compelling theoretical and empirical arguments.
- Value & Impact: ⭐⭐⭐⭐⭐ Establishes a foundational paradigm for high-dimensional, non-Gaussian state estimation and partially observable continuous planning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Cross-Attentive Bayesian Low-Rank Adaptation for Multimodal Uncertainty Estimation](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/cross_attentive_bayesian_low_rank_adaptation_for_multimodal_uncertainty_estimati/)
- [\[CVPR 2026\] ReBaPL: Repulsive Bayesian Prompt Learning](../../CVPR2026/multimodal_vlm/rebapl_repulsive_bayesian_prompt_learning.md)
- [\[CVPR 2026\] Adapting Point Cloud Analysis via Multimodal Bayesian Distribution Learning](https://en.papernotes.org/CVPR2026/multimodal_vlm/adapting_point_cloud_analysis_via_multimodal_bayesian_distribution_learning/)
- [\[AAAI 2026\] MacVQA: Adaptive Memory Allocation and Global Noise Filtering for Continual Visual Question Answering](../../AAAI2026/multimodal_vlm/macvqa_adaptive_memory_allocation_and_global_noise_filtering_for_continual_visua.md)
- [\[ICML 2025\] Importance Corrected Neural JKO Sampling](../../ICML2025/multimodal_vlm/importance_corrected_neural_jko_sampling.md)

</div>

<!-- RELATED:END -->

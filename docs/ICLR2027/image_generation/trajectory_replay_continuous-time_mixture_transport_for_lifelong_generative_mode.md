---
title: >-
  [Paper Note] Trajectory Replay: Continuous-Time Mixture Transport for Lifelong Generative Models
description: >-
  [ICLR 2027][Image Generation][Trajectory Replay] Trajectory replay replaces sample-level generative replay with intermediate-time velocity-field regression and MeanFlow updates, recovering exact probability-path mixtures while outperforming replay and distillation baselines on image and biological continual generation.
tags:
  - ICLR 2027
  - Image Generation
  - Continual Learning
  - Flow Matching
  - Trajectory Replay
date: 2026-12-19
content_hash: 03b4f2ae10b5d388
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/trajectory_replay_continuous-time_mixture_transport_for_lifelong_generative_mode/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/trajectory_replay_continuous-time_mixture_transport_for_lifelong_generative_mode/) for clean math rendering, diagrams, and cross-venue search.

# Trajectory Replay: Continuous-Time Mixture Transport for Lifelong Generative Models

**Conference**: ICLR 2027  
**arXiv**: [2610.26749](https://arxiv.org/abs/2610.26749)  
**OpenReview**: [https://openreview.net/forum?id=q3ecauFvlI](https://openreview.net/forum?id=q3ecauFvlI)  
**Code**: [https://github.com/valence-labs/trajectory_replay](https://github.com/valence-labs/trajectory_replay)  
**Area**: Image Generation  
**Keywords**: Continual Learning, Flow Matching, Trajectory Replay, Probability Path Mixture, Mean Velocity Distillation  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/trajectory_replay_continuous-time_mixture_transport_for_lifelong_generative_mode/](https://en.papernotes.org/ICLR2027/image_generation/trajectory_replay_continuous-time_mixture_transport_for_lifelong_generative_mode/)  

## TL;DR
This paper introduces trajectory replay for continual learning of continuous-time generative models (flow matching and diffusion), regressing an updated velocity field directly against a frozen historical velocity at intermediate trajectory times rather than simulating full replay samples, proving it recovers the exact density-weighted mixture of probability paths and outperforming generative replay and diffusion distillation across class-incremental image generation and biological perturbation benchmarks.

## Background & Motivation
Continuous-time generative models, notably flow matching and diffusion models, have become foundational across image synthesis and scientific modeling. In practice, new data distributions arrive sequentially, while joint retraining over all accumulated data grows prohibitively expensive or is blocked by privacy and licensing constraints. Under memory-free continual learning, generative replay is the dominant paradigm: a frozen model from earlier tasks generates synthetic samples that are mixed with incoming real data to train the updated model and mitigate catastrophic forgetting.

Applying sample-level generative replay to continuous-time models hits a structural bottleneck. Generating every replay sample requires integrating the underlying ordinary differential equation (ODE) all the way from $t=0$ to $t=1$, incurring heavy simulation cost per training step while compounding numerical discretization error along the full trajectory. Worse still, the resulting imperfect terminal samples $\tilde{\bm{x}}_1$ are treated as real historical data, so the student's optimum converges to a degraded synthetic distribution rather than the true historical density. Even recent stabilization methods such as Generative Distillation still generate full samples before renoising them for teacher supervision, and most continual generative methods remain empirical without a formal characterization of the distribution induced by sequential updates.

This paper shifts from generating terminal samples to aligning transport dynamics directly along the trajectory: since historical knowledge already resides in the frozen velocity field, supervision can be queried at intermediate times without ever pushing particles to $t=1$. **Core idea: formulate continual flow matching as trajectory-level velocity-field regression (Trajectory Replay) that aligns the updated field with the frozen historical velocity at randomly truncated intermediate states and with the incoming task's conditional flow-matching target, paired with a matching MeanFlow continual update rule that learns the exact mixture of task probability paths in only a few network evaluations.**

## Method

### Overall Architecture
Given a frozen historical velocity field $b^{\theta_{\leq k}}$ summarizing the first $k$ tasks (optionally paired with a frozen mean velocity $V^{\theta_{\leq k}}$) and an incoming dataset $\mathcal{D}_{k+1}$ for task $k+1$, trajectory replay warm-starts the updated joint velocity field $v^{\theta_{\leq k+1}}$ by copying the previous parameters. At each optimization step, a shared intermediate time $t \sim \mathcal{U}(\varepsilon, 1]$ is sampled and two parallel branches supply supervision: the historical branch integrates prior noise under the frozen model only up to time $t$ (via an ODE solver or few-step MeanFlow jumps) to reach a probe state $\bm{x}_t$ and regresses $v^{\theta_{\leq k+1}}$ onto the frozen velocity $b^{\theta_{\leq k}}_t(\bm{x}_t)$, while the incoming branch computes standard conditional flow matching (CFM) loss on real data from $\mathcal{D}_{k+1}$. Both terms are combined via a stability-plasticity weight $\lambda_k \in (0, 1)$. When using the MeanFlow backend, a joint mean velocity $V^{\theta_{\leq k+1}}$ is co-trained in the same step so the next continual update can jump to intermediate states in 1 to 4 steps.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Frozen Historical Model + Incoming Task Data"] --> B["Sample Shared Time t"]
    B --> C["Historical Branch: Partial Trajectory Rollout<br/>ODE Integration or Few-Step MeanFlow Jump to x_t"]
    B --> D["Incoming Branch: Conditional Flow Matching<br/>Sample Conditional State and Velocity"]
    C --> E["Trajectory-Level Velocity Regression<br/>Weight λ on Historical Field, 1-λ on Incoming Field"]
    D --> E
    E --> F["Stability-Plasticity Weighting Schedule<br/>Equal-Task Rule or Validation-Driven Adaptive Selection"]
    F --> G["MeanFlow Continual Update<br/>Joint Residual Training of V_s,t for Next-Step Replay"]
    G --> H["Output: Updated Joint Velocity and Mean Velocity"]
```

### Key Designs

**1. Trajectory-Level Velocity Regression: Bypassing Terminal Sample Generation to Mix Probability Paths**

Standard generative replay must integrate historical trajectories to $t=1$ and treat the generated endpoints as training data, doubling simulation work and injecting discretization artifacts directly into the target distribution. Trajectory replay instead regresses the joint velocity field $v_t$ against both the frozen historical velocity $b_t$ and the incoming velocity $b'_t$ across all intermediate times $t \in (0, 1]$:

$$\mathcal{J}(v; b, b') := \int_0^1 \Big( \lambda \, \mathbb{E}_{p_t}\big[\|v_t(\bm{x}) - b_t(\bm{x})\|_2^2\big] + (1-\lambda)\, \mathbb{E}_{p'_t}\big[\|v_t(\bm{x}) - b'_t(\bm{x})\|_2^2\big] \Big)\, \mathrm{d}t$$

In practice, the incoming marginal velocity is replaced without bias by the conditional flow-matching velocity on incoming data, while the historical branch integrates prior noise under the frozen model only up to a uniformly sampled $t$ to obtain $\bm{x}_t$ and queries the frozen model's own velocity at that state.

This design yields three advantages. First, Propositions 3.1 and Theorem 3.2 establish that the unique global minimizer is the pointwise density-weighted average of the two task velocities, generating the exact mixture probability path $\rho_t^\star = \lambda p_t + (1-\lambda) p'_t$ that recovers $\tilde{q} = \lambda q + (1-\lambda) q'$ at $t=1$; moreover, reweighting time by a positive schedule $\kappa_t$ makes the trajectory objective exactly equal to the weighted terminal forward KL divergence $\lambda D_{\mathrm{KL}}(p_1 \parallel \rho_1) + (1-\lambda) D_{\mathrm{KL}}(p'_1 \parallel \rho_1)$, whose mode-covering property naturally resists task collapse. Second, stopping at random $t$ reduces expected teacher evaluations from $\lceil 1/h \rceil$ to $\lceil t/h \rceil + 1 \approx \frac{1}{2h} + 1$ and cuts the expected Euler global discretization error bound by more than half. Third, and most importantly, it changes where solver error lands: even if numerical integration slightly perturbs $\bm{x}_t$, the frozen teacher still returns its exact velocity at that probe location, so solver error only shifts where the student is queried rather than corrupting supervision targets with degraded synthetic data.

**2. MeanFlow Continual Update: Compressing Historical Replay to Few-Step Jumps**

Although early stopping halves ODE simulation cost, fine-grained solvers or heavy backbones still require many function evaluations per training step. To remove this dependence on solver steps, the authors maintain a mean velocity $V_{s,t}(\bm{x}_s) = \frac{1}{t-s}\int_s^t b_\tau(\bm{x}_\tau)\,\mathrm{d}\tau$ whose induced flow map $\bm{X}_{s,t}(\bm{x}_s) = \bm{x}_s + (t-s)V_{s,t}(\bm{x}_s)$ jumps directly from $0$ to any intermediate time $t$ in $N$ steps (e.g., $N=1$ or $4$).

To keep the mean velocity valid across sequential tasks without ever forming the mixture velocity explicitly, the authors lift trajectory replay to the MeanFlow identity residual $\mathcal{R}_{s,t}(V, b)$ and minimize the weighted two-task residual objective:

$$\mathcal{K}(V; b, b') := \int_0^1 \!\! \int_s^1 \Big( \lambda \, \mathbb{E}_{p_s}\big[\|\mathcal{R}_{s,t}(V, b)(\bm{x})\|_2^2\big] + (1-\lambda)\, \mathbb{E}_{p'_s}\big[\|\mathcal{R}_{s,t}(V, b')(\bm{x})\|_2^2\big] \Big)\, \mathrm{d}t\,\mathrm{d}s$$

Proposition 3.3 proves that the stop-gradient semigradient of $\mathcal{K}$ vanishes if and only if $V$ satisfies the MeanFlow identity for the mixture velocity $v^\star$, uniquely recovering the mixture mean velocity $V^\star_{s,t}$. Because $\mathcal{K}$ depends only on the two instantaneous teachers (the frozen historical field and the incoming conditional velocity), $V^{\theta_{\leq k+1}}$ is co-trained alongside $v^{\theta_{\leq k+1}}$ in the same update while reusing the same rolled-out states $\bm{x}_t$, and both fields are passed forward together to the next task.

**3. Stability-Plasticity Weighting Schedule: Controlling Global Mass Across Task Streams**

Unrolling the mixture across $K$ sequential updates reveals that $\lambda_k$ governs not only the single-step trade-off but also the global proportion of every past task in the final distribution. Holding $\lambda_k$ constant causes any task introduced $m$ updates earlier to decay geometrically as $\lambda^m(1-\lambda)$, progressively erasing early tasks.

The authors evaluate two schedules. The parameter-free equal-task rule sets $\lambda_k = k/(k+1)$, keeping all $k+1$ accumulated tasks uniformly weighted at $1/(k+1)$ without validation sweeps. The adaptive rule sweeps candidate $\lambda$ values at each update and selects the best retention-adaptation point on old- and new-task validation sets (e.g., validation FID or energy distance). Empirically, trajectory replay remains strong even under the parameter-free equal-task schedule, whereas generative replay suffers under equal-task weighting and forces adaptive selection to discount its low-fidelity synthetic samples.

### Loss & Training
At update $k+1$, parameters are warm-started by copying $\theta_{\leq k}$ while the historical teacher remains frozen. Each step draws a shared time $t \sim \mathcal{U}(\varepsilon, 1]$ under a linear Gaussian conditional path ($\alpha_t = t$, $\sigma_t = 1-t$, conditional velocity $b_{t|1}(\bm{x}\mid\bm{x}_1) = \bm{x}_1 - \bm{x}_0$). The instantaneous velocity field minimizes $\mathcal{J}^{k+1} = \lambda_k \mathcal{L}_{\mathrm{hist}} + (1-\lambda_k)\mathcal{L}_{\mathrm{inc}}$. With the MeanFlow backend, $V^{\theta_1}$ is first distilled from the task-1 field; thereafter, each step rolls out $\bm{x}_t$ with $N$ uniform flow-map jumps, sets $s = t$, samples endpoints $\tau_{\mathrm{o}}, \tau_{\mathrm{n}}$ (set to $s$ with diagonal probability $p_{\mathrm{diag}}$), and updates $\theta^V$ via the semigradient of $\mathcal{K}^{k+1}$.

## Key Experimental Results

### Main Results
Across three class-incremental image generation benchmarks (5-task Fashion-MNIST, 5-task CIFAR-10, and 3-task latent-space ImageNet-100; mean over 3 seeds), trajectory replay achieves the best non-joint FID on all three datasets and the lowest class-mass KL divergence (KLD) on both unconditional streams:

| Method | Fashion-MNIST FID↓ | Fashion-MNIST KLD↓ | CIFAR-10 FID↓ | CIFAR-10 KLD↓ | ImageNet-100 FID↓ |
|--------|--------------------|--------------------|---------------|---------------|-------------------|
| Joint training (all data; upper bound) | 12.5 (±0.5) | 0.040 (±0.010) | 25.9 (±0.1) | 0.100 (±0.020) | 50.7 (±0.7) |
| Flow matching naive fine-tuning | 64.6 (±11.4) | 5.427 (±2.446) | 51.2 (±4.0) | 1.189 (±0.172) | 103.4 (±2.6) |
| Best LoRA (r=32, α=64) | 66.2 (±11.2) | 5.107 (±2.146) | 50.0 (±3.0) | 1.069 (±0.115) | 104.6 (±2.3) |
| Generative replay (diffusion) | 184.9 (±12.6) | 3.680 (±1.320) | 84.3 (±9.1) | 0.590 (±0.110) | 106.3 (±2.5) |
| Generative distillation (diffusion) | 25.5 (±1.1) | 0.290 (±0.040) | 38.5 (±4.4) | 0.230 (±0.080) | 85.5 (±3.4) |
| Generative replay (ODE, adaptive λ) | 35.0 (±2.4) | 0.493 (±0.131) | 43.3 (±2.3) | 0.501 (±0.046) | 88.4 (±1.3) |
| Generative replay (MF-1, adaptive λ) | 52.2 (±2.7) | 0.748 (±0.280) | 55.8 (±7.7) | 0.531 (±0.081) | 151.0 (±25.7) |
| **Trajectory replay (ODE, adaptive λ)** | 21.1 (±3.6) | 0.190 (±0.090) | **31.4** (±0.9) | 0.272 (±0.055) | **70.0** (±5.8) |
| **Trajectory replay (MF-1, adaptive λ)** | 20.2 (±2.2) | 0.140 (±0.008) | 33.3 (±0.5) | 0.332 (±0.066) | 70.7 (±5.3) |
| **Trajectory replay (MF-4, equal-task λ)** | **18.0** (±1.7) | 0.090 (±0.030) | 35.1 (±3.1) | **0.211** (±0.023) | 75.3 (±6.8) |

Trajectory replay also delivers the strongest memory-free performance in two biological continual-learning case studies:
- **Single-cell transcriptomics perturbation modeling (Parse-PBMC, 5-donor stream, higher Pearson Δ is better)**: naive fine-tuning collapses to 0.064 Retention and 0.154 Held-out generalization; ODE generative replay (equal-task λ) reaches 0.471 Fit / 0.403 Retention / 0.330 Held-out; **ODE trajectory replay (equal-task λ) achieves 0.515 Fit / 0.450 Retention / 0.348 Held-out**, closely tracking privileged Real Replay (0.496 / 0.500 / 0.355) without storing cells, while 1-step MF-1 matches ODE performance (0.514 / 0.449 / 0.349).
- **Continual phenotypic microscopy (RxRx1, 3-batch 6-channel U2OS-01→02→03 stream)**: ODE trajectory replay (adaptive λ) lowers pooled FID to **16.8** and DINOv2 FDD to **96.1**, clearly ahead of ODE generative replay (22.0 FID / 119.0 FDD) and diffusion distillation (46.4 FID / 218.2 FDD), while improving the oldest batch (U2OS-01) from 71.4 to 39.6 FID.

### Ablation Study
The table below summarizes backend (ODE vs. MeanFlow steps) and weighting-policy (adaptive vs. equal-task) ablations on the 3-batch RxRx1 microscopy stream:

| Config | RxRx1 U2OS-01 FID↓ | RxRx1 Pooled FID↓ | RxRx1 DINOv2 FDD↓ | Note |
|--------|--------------------|-------------------|-------------------|------|
| Joint training (all data) | 29.7 (±0.2) | 12.3 (±0.2) | 66.4 (±1.4) | Privileged upper bound |
| Real replay (stored data) | 29.7 (±0.4) | 12.2 (±0.3) | 66.1 (±1.0) | Privileged stored-image reference |
| Generative replay (ODE, adaptive λ) | 71.4 (±0.3) | 22.0 (±0.1) | 119.0 (±1.6) | Severe forgetting on oldest batch |
| Generative replay (ODE, equal-task λ) | 70.9 (±1.1) | 22.2 (±0.2) | 121.4 (±1.7) | Schedule change cannot fix sample drift |
| Trajectory replay (ODE, adaptive λ) | 39.6 (±0.3) | **16.8** (±0.2) | **96.1** (±1.9) | ~11.5 teacher evals/step; best memory-free result |
| Trajectory replay (ODE, equal-task λ) | 40.5 (±0.4) | 17.2 (±0.4) | 99.5 (±2.9) | Tuning-free schedule within 0.4 FID |
| Trajectory replay (MF-4, equal-task λ) | 46.4 (±3.4) | 18.9 (±0.7) | 101.7 (±2.4) | 4 flow-map jumps; still beats generative replay |
| Trajectory replay (MF-1, equal-task λ) | 48.9 (±4.5) | 19.4 (±1.2) | 102.2 (±3.2) | Only 2 evals (~6× cheaper replay) for ~2.2 FID cost |

### Key Findings
- **Sharp asymmetry under few-step replay**: replacing the ODE backend with 1-step MeanFlow (MF-1) leaves trajectory replay virtually intact on CIFAR-10 (31.4→33.3), ImageNet-100 (70.0→70.7), and Parse-PBMC (Held-out 0.348→0.349), whereas generative replay degrades severely (ImageNet-100 FID jumps from 88.4 to 151.0; Parse-PBMC drops ~10%) because it requires high-fidelity terminal samples rather than intermediate probe states.
- **Adaptive weights reveal quality discounting in generative replay**: on Fashion-MNIST, CIFAR-10, and RxRx1, adaptive λ for trajectory replay closely tracks the theoretical equal-task curve $\lambda_k = k/(k+1)$, whereas generative replay selects systematically lower weights because validation FID penalizes heavily weighting its degraded synthetic samples.
- **End-to-end speedup and MeanFlow break-even regime**: ODE trajectory replay accelerates full continual training by $1.22\times$ (FMNIST) to $1.65\times$ (ImageNet-100, saving 25.5 hours) over ODE generative replay. MeanFlow is not uniformly faster: on cheap-teacher benchmarks like FMNIST (where ~10 ODE steps suffice), ODE is cheaper, while on expensive high-dimensional teachers (ImageNet-100, RxRx1), MeanFlow's fixed co-training cost pays off substantially.
- **Non-replay memory-free methods fail to retain old distributions**: LoRA (even up to rank $r=32$) and gradual fine-tuning (GFT) fail on both image and single-cell streams because bounding parameter drift or annealing a transient anchor leaves no persistent target for historical densities at the end of the update.

## Highlights & Insights
- **Shifting where discretization error lands**: in generative replay, solver errors corrupt the synthetic training data and permanently bias the student's optimum; in trajectory replay, the solver only selects a query coordinate while the frozen teacher supplies its exact velocity there, turning target corruption into a benign support shift.
- **Tight theoretical and algorithmic unification**: starting from static forward-KL minimization, the paper derives the exact density-weighted mixture velocity and lifts the identical mixture principle to MeanFlow residuals, giving the stability-plasticity weight $\lambda$ an exact probabilistic meaning as mixture mass.
- **Broad transferability to scientific and multimodal flow models**: any continuous-time generative model built on flow matching or stochastic interpolants (e.g., protein design, molecular conformers, or video flow models) can directly adopt this truncated-trajectory velocity regression for privacy-preserving continual updates.

## Limitations & Future Work
- **Compounding approximation error over long streams**: partial simulation mitigates ODE solver error but cannot remove the frozen historical model's own modeling error; experiments span at most five tasks, and long-horizon drift (evidenced by KLD still trailing joint training) remains to be tested.
- **MeanFlow JVP memory overhead and adaptive sweep cost**: computing the MeanFlow residual requires a Jacobian-vector product (JVP) whose memory footprint scales with state dimensionality, restricting its use in high-resolution microscopy, while adaptive λ selection requires a full training run per candidate weight at every update.
- **Flow-matching specificity**: the formulation relies on continuous-time flow matching and probability-path mixtures, leaving extensions to discrete autoregressive models open; future work can also replace MeanFlow with lighter JVP-free few-step distillation backends.

## Related Work & Insights
- **vs Generative Replay (Shin et al., 2017; Gao & Liu, 2023)**: generative replay simulates full trajectories to $t=1$ to synthesize training samples, whereas trajectory replay stops at intermediate $t$ and regresses the frozen velocity field directly, cutting expected evaluations roughly in half and avoiding corrupted-data bias.
- **vs Generative Distillation (Masip et al., 2025)**: both query a frozen teacher for supervision, but generative distillation still generates full samples and renoises them; trajectory replay eliminates full generation and renoising altogether and outperforms it across both natural images and RxRx1 microscopy (16.8 vs. 46.4 FID).
- **vs Feature Replay (Liu et al., 2020)**: both avoid expensive pixel-level synthesis, but feature replay synthesizes substitute activations at a fixed network layer and remains bounded by generator fidelity; viewed as a continuous-depth neural ODE, trajectory replay runs a randomly resampled temporal prefix and queries the frozen residual branch directly without synthesizing substitute features.
- **vs Inference-Time Mixtures and Annealing (Liu, 2022; Thorkelsdottir & Banerjee, 2026)**: prior probability-path mixture work focuses on inference-time composition of frozen models or annealing an old model toward a new task; this paper uses probability-path mixtures as a continual training objective that simultaneously preserves history and integrates new data.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Recasts continual generative replay as trajectory-level velocity regression and probability-path mixture transport, cleanly extended to MeanFlow continual updates.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thorough evaluation across controlled Gaussian simulations, three class-incremental image benchmarks, and two real biological modalities (single-cell transcriptomics and microscopy) with detailed cost and backend ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear theoretical derivations tightly connected to empirical diagnostics on error mechanisms, weighting schedules, and compute break-even points.
- Value: ⭐⭐⭐⭐☆ Provides a principled, practical memory-free continual-learning paradigm for flow-based models, with long-horizon scaling and JVP memory overhead left for future refinement.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] One-Step Generative Modeling via Unbalanced Optimal Transport](one-step_generative_modeling_via_unbalanced_optimal_transport.md)
- [\[ICML 2025\] Gaussian Mixture Flow Matching Models](../../ICML2025/image_generation/gaussian_mixture_flow_matching_models.md)
- [\[ICLR 2026\] JointDiff: Bridging Continuous and Discrete in Multi-Agent Trajectory Generation](../../ICLR2026/image_generation/jointdiff_bridging_continuous_and_discrete_in_multi-agent_trajectory_generation.md)
- [\[ICCV 2025\] SANA-Sprint: One-Step Diffusion with Continuous-Time Consistency Distillation](../../ICCV2025/image_generation/sana-sprint_one-step_diffusion_with_continuous-time_consistency_distillation.md)
- [\[ICLR 2026\] Conditionally Whitened Generative Models for Probabilistic Time Series Forecasting](../../ICLR2026/image_generation/conditionally_whitened_generative_models_for_probabilistic_time_series_forecasti.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] Are we really tilting? The mechanics of reward guidance in flow and diffusion models
description: >-
  [NeurIPS 2026][Image Generation][Reward Guidance] This paper theoretically proves that reward hacking and mode-selection failure in reward-guided flow and diffusion models stem from the finite-particle plug-in approximation of the Doob $h$-function, proposing a zero-overhead closed-form reward damping schedule to eliminate within-mode collapse and clarifying how Best-of-$n$ sampling compensates for cross-mode selection.
tags:
  - "NeurIPS 2026"
  - "Image Generation"
  - "Reward Guidance"
  - "Flow Matching & Diffusion Models"
  - "Reward Hacking"
  - "Doob h-Transform"
  - "Reward Damping Schedule"
content_hash: aaeb818dc070a706
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/are_we_really_tilting_the_mechanics_of_reward_guidance_in_flow_and_diffusion_mod/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/are_we_really_tilting_the_mechanics_of_reward_guidance_in_flow_and_diffusion_mod/) for clean math rendering, diagrams, and cross-venue search.

# Are we really tilting? The mechanics of reward guidance in flow and diffusion models

**Conference**: NeurIPS 2026  
**arXiv**: [2606.02884](https://arxiv.org/abs/2606.02884)  
**Code**: [https://github.com/sanjitdp/reward-guidance](https://github.com/sanjitdp/reward-guidance)  
**Area**: Image Generation  
**Keywords**: Reward Guidance, Flow Matching & Diffusion Models, Reward Hacking, Doob h-Transform, Reward Damping Schedule  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/are_we_really_tilting_the_mechanics_of_reward_guidance_in_flow_and_diffusion_mod/](https://en.papernotes.org/NeurIPS2026/image_generation/are_we_really_tilting_the_mechanics_of_reward_guidance_in_flow_and_diffusion_mod/)  

## TL;DR
This paper theoretically proves that reward hacking and mode-selection failure in reward-guided flow and diffusion models stem from the finite-particle plug-in approximation of the Doob $h$-function, proposing a zero-overhead closed-form reward damping schedule to eliminate within-mode collapse and clarifying how Best-of-$n$ sampling compensates for cross-mode selection.

## Background & Motivation
Flow matching and diffusion models have become the dominant generative paradigm across text-to-image (T2I) synthesis, molecular conformation generation, and protein design. In many downstream applications, sampling from the pretrained base distribution $\rho_1(x)$ is insufficient; practitioners instead seek to steer the generative process at inference time toward the reward-tilted measure $\tilde{\rho}_1(x) \propto \rho_1(x) e^{\lambda r(x)}$ for a given reward function $r(x)$ and inverse temperature $\lambda$. Theoretically, the Doob $h$-transform within the stochastic interpolant framework achieves exact sampling from this tilted distribution by adding the value-function score $\nabla \log h_t(x)$ (where $h_t(x) = \mathbb{E}[e^{\lambda r(X_1)} \mid X_t = x]$) to the probability flow ODE. In practice, however, increasing the guidance scale $\lambda$ notoriously triggers reward hacking—samples over-optimize the reward at the expense of realism and fidelity to the base distribution—while the empirical necessity of Best-of-$n$ sampling for strong guided performance remains poorly understood.

Prior studies have largely attributed reward hacking to the vulnerability of complex neural reward functions or implicit biases in diffusion training. Yet this explanation cannot resolve a fundamental contradiction: even in idealized settings where the base distribution is exactly known and the reward function is completely smooth and concave (such as Gaussian or Gaussian mixture targets paired with a quadratic reward), practical reward guidance algorithms still deviate severely from the true reward-tilted distribution. Where does this systematic bias truly originate?

This paper investigates the approximation gap between the exact Doob $h$-transform and practical inference algorithms: because the conditional expectation $h_t(x)$ is intractable, practical methods such as GLASS flows and Diamond maps approximate it using a $k$-particle plug-in estimator $\hat{h}_t^{(k)}(x) = \frac{1}{k}\sum_{i=1}^k e^{\lambda r(X_1^{(i)})}$ before taking the logarithm and spatial gradient. **Core idea: prove that the nonlinear logarithmic transformation of the finite-particle plug-in estimator systematically induces both within-mode mean overshoot with exponential covariance collapse and a complete lack of long-range cross-mode attraction, then derive a zero-cost closed-form time-dependent reward damping schedule to correct within-mode bias alongside Best-of-$n$ sampling to restore mode selection.**

## Method

### Overall Architecture
The analysis and correction framework centers on the inference-time reward guidance pipeline built upon stochastic interpolants and the Doob $h$-transform. Given a pretrained velocity field $b_t(x)$ and the memoryless noise schedule $\sigma_t = \sqrt{2(1-t)/t}\,I_d$, standard algorithms draw $k$ lookahead particles from the conditional posterior $p_{1|t}(\cdot \mid x)$ at each inference step to form the plug-in guidance flow, which induces within-mode over-concentration and cross-mode blindness. By analytically contrasting the exact Doob $h$-transform against the finite-particle plug-in flow, this paper establishes a two-level correction mechanism combining time-dependent reward damping with multi-trajectory Best-of-$n$ selection: within each trajectory, a time-varying damping schedule $\lambda_t$ replaces the constant $\lambda$ to prevent covariance collapse, while across trajectories, $n$ independently seeded damped trajectories are evaluated at termination to recover high-reward mode weights.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Gaussian noise x_0 and reward r(x)"] --> B["Finite-particle plug-in flow bias analysis<br/>Sample k lookahead particles from posterior"]
    B --> C["Mode selection failure and Best-of-n compensation<br/>Evolve n independent seeds against zero-gradient traps"]
    C --> D["Closed-form time-dependent reward damping schedule<br/>Scale guidance strength over time to fix collapse"]
    D --> E["Generated sample x_1 matching analytic reward tilt"]
```

### Key Designs

**1. Finite-particle plug-in flow bias analysis: revealing within-mode mean overshoot and exponential covariance collapse**

Conventional wisdom treats the error of the $k$-particle plug-in estimator $\hat{h}_t^{(k)}(x)$ as mere Monte Carlo variance, but this paper proves that as the ODE solver step size approaches zero, the discrete Euler trajectory converges uniformly in probability to a deterministic "plug-in flow" governed by the expected drift $u_t^{(k)}(x) = \mathbb{E}[\nabla \log \hat{h}_t^{(k)}(X_t) \mid X_t = x]$. Under a unimodal Gaussian target $\mathcal{N}(\mu, \Sigma)$ and quadratic reward $r(x) = -\lVert x - a \rVert_2^2$, the exact Doob $h$-transform drift contains an inverse conditional covariance damping factor $(I_d + 2\lambda \Sigma_{1|t})^{-1}$. When $k=1$, however, the logarithm and exponential cancel prior to differentiation, reducing $\nabla \log \hat{h}_t^{(1)}(x)$ to the direct gradient at a single conditionally sampled endpoint and completely dropping the conditional covariance penalty.

Dropping this factor severely distorts the terminal distribution along every eigendirection of $\Sigma$ (with eigenvalue $\sigma > 0$, letting $x = \lambda \sigma$): whereas the exact tilted distribution has a rationally increasing mean pull $\frac{2x}{1+2x}$ and polynomially decaying variance $\frac{\sigma}{1+2x}$, the $k=1$ plug-in flow exhibits a mean pull of $\sqrt{\pi x}e^{-x}\operatorname{erfi}(\sqrt{x})$ (which overshoots 1 around $x \approx 0.854$, pulling the mean past the reward maximizer $a$) and contracts the terminal covariance exponentially fast as $\sigma e^{-2x}$. Crucially, the paper proves that in the $\infty$-Wasserstein metric, the terminal distribution of the $k$-particle plug-in flow remains tied to the single-particle flow:

$$W_{\infty}(\tilde{\rho}_1^{(k)}, \tilde{\rho}_1^{(1)}) \lesssim \sqrt{\log k}$$

Consequently, increasing the particle count $k$ mitigates reward hacking only at a logarithmic rate, meaning exponentially many particles are required to resolve within-mode collapse—making brute-force particle scaling computationally intractable.

**2. Mode selection failure and Best-of-n compensation: crossing distant mode gradient blind spots via multiple initial seeds**

For a multimodal Gaussian mixture target $\sum_{i=1}^m \pi_i \mathcal{N}(\mu_i, \Sigma_i)$, the exact Doob $h$-transform drift is a weighted sum of component-wise guidance terms where component $i$ receives weight proportional to $\pi_i \rho_{it}(x) h_{it}(x)$. Because $h_{it}(x)$ integrates the exponential of the reward, a distant mode with a sufficiently high reward exerts an exponentially amplified long-range pull that steers trajectories across modes. In contrast, under the $k=1$ plug-in flow, the guidance drift takes the form $u_t^{(1)}(x) = -2\lambda \mathbb{E}[\nabla \bar{X}_1(x)^{\top}(\bar{X}_1(x) - a)]$, where the reward enters solely through the linear displacement between the conditional sample and the target. Because a particle drawn from $p_{1|t}(\cdot \mid x)$ almost always lands in the mode closest to $x$, distant high-reward modes contribute negligibly to the Jacobian expectation regardless of their reward magnitude.

In a representative symmetric bimodal mixture $\frac{1}{2}\mathcal{N}(\mu, \sigma^2) + \frac{1}{2}\mathcal{N}(-\mu, \sigma^2)$ with a step indicator reward $r(x) = -R\mathbf{1}_{x<0}$, the reward gradient is zero almost everywhere, causing the $k$-particle plug-in flow for any finite $k \ge 1$ to coincide exactly with the symmetric unguided flow and land in the optimal positive mode with probability $\tilde{p}_1^{(k)} = 1/2$ (whereas the true tilted probability $(1+e^{-\lambda R})^{-1}$ approaches 1 exponentially). Under this mechanism, cross-mode reweighting can only be achieved through the initial noise seed: running $n$ independent finite-$k$ plug-in trajectories and selecting the highest-reward terminal output (Best-of-$n$) raises the correct-mode probability to $1 - 2^{-n}$, theoretically grounding why Best-of-$n$ sampling is essential to compensate for the mode-selection failure of plug-in guidance.

**3. Closed-form time-dependent reward damping schedule: aligning with the analytic unimodal tilt at zero extra compute**

Since scaling up the particle count $k$ is prohibitively slow and expensive, and neither reducing the constant scale $\lambda$ nor switching to a non-memoryless noise schedule (which introduces initial value function bias $\Psi \succ 0$) can simultaneously match the analytic mean and covariance, the paper derives a closed-form time-dependent reward damping schedule by matching the $k=1$ plug-in drift to the exact Doob $h$-transform drift for an isotropic Gaussian target $\mathcal{N}(\mu, \sigma^2 I_d)$. Specifically, at time $t \in [0, 1]$, the exact guidance drift differs from the $k=1$ plug-in drift by the scalar factor $(1 + 2\lambda \Sigma_{1|t})^{-1}$, where the conditional posterior variance is $\Sigma_{1|t} = \frac{(1-t)^2 \sigma^2}{(1-t)^2 + t^2 \sigma^2} I_d$. Replacing the constant scale $\lambda$ with this factor yields the monotonically increasing reward damping schedule:

$$\lambda_t = \frac{\lambda}{1 + 2\lambda \sigma_{\mathrm{damp}}^2 \frac{(1-t)^2}{(1-t)^2 + t^2 \sigma_{\mathrm{damp}}^2}}$$

Early in generation ($t \to 0$), posterior uncertainty is large and the plug-in estimator's aggressive bias is most severe, so $\lambda_t$ strongly dampens the guidance scale to prevent mean overshoot and early variance collapse; as $t \to 1$ and the conditional sample sharpens, $\lambda_t$ smoothly ramps up to the full target $\lambda$. In complex high-dimensional settings with unknown covariance, treating $\sigma_{\mathrm{damp}} > 0$ as a single tunable hyperparameter ($\sigma_{\mathrm{damp}} = 0$ recovers constant $\lambda$) eliminates within-mode reward hacking with zero additional lookahead particles ($8\times$ less compute than $k=8$).

### Loss & Training
This work focuses on inference-time guidance mechanics and requires no fine-tuning of base generative models. For the synthetic 2D checkerboard benchmark, the base velocity field $b_t$ is parameterized as a 4-layer MLP with 256 hidden units and GELU activations, trained via standard linear-interpolant flow matching $I_t = (1-t)\epsilon + t X_1$ for $5 \times 10^5$ steps (Adam optimizer, learning rate $10^{-3}$ with cosine annealing, batch size 4096, EMA decay 0.9999). For text-to-image experiments, the pretrained 12B-parameter `FLUX.1-dev` model is evaluated at $512 \times 512$ resolution over 28 inference steps, using a 5-inner-step Diamond map to sample $(X_1 \mid X_t = x)$ and applying unit-norm-rescaled plug-in guidance gradients with the reward damping schedule $\lambda_t$ across 5 outer guidance steps where $\sigma_t \le 0.9$.

## Key Experimental Results

### Main Results
Quantitative evaluations are conducted on the 2D checkerboard benchmark (18 uniformly filled squares with a Gaussian bump reward $r(x) = \exp(-\lVert x - c \rVert_2^2 / (2\sigma_r^2))$ at $\lambda=10$, 5000 samples per condition) and `FLUX.1-dev` text-to-image mode selection (scored by `Qwen2.5-VL-3B` on whether a neon sign clearly reads "ECLIPSE", reporting VLM probability $\mathrm{sigmoid}(\log p(\text{Yes}) - \log p(\text{No}))$):

| Dataset / Task | Method Config | Metric 1 | Metric 2 | Note |
|---|---|---|---|---|
| 2D Checkerboard ($\lambda=10$) | Analytic tilt (Ground Truth) | Mean reward: $0.914 \pm 0.003$ | Cov. trace: $0.457 \pm 0.021$ | Exact target distribution via rejection sampling |
| 2D Checkerboard ($\lambda=10$) | Plug-in ($k=1$) | Mean reward: $0.764 \pm 0.004$ | Cov. trace: $1.930 \pm 0.048$ | Fails to attract distant modes; samples scatter |
| 2D Checkerboard ($\lambda=10$) | Plug-in ($k=8$) | Mean reward: $0.804 \pm 0.007$ | Cov. trace: $1.397 \pm 0.068$ | $8\times$ compute yields only marginal reward gain |
| 2D Checkerboard ($\lambda=10$) | Best-of-$4$ ($k=1$, undamped) | Mean reward: $0.978 \pm 0.002$ | Cov. trace: $0.107 \pm 0.010$ | Selects mode but suffers severe within-mode collapse |
| 2D Checkerboard ($\lambda=10$) | **Best-of-$4$, $\sigma_{\mathrm{damp}}=0.2$ (Ours)** | **Mean reward: $0.920 \pm 0.004$** | **Cov. trace: $0.429 \pm 0.022$** | **Simultaneously matches analytic mean and covariance** |
| FLUX.1 (ECLIPSE DINER) | Unguided (Baseline) | $n=1$ prob: $0.781 \pm 0.074$ | $n=16$ prob: $0.904 \pm 0.008$ | Base model text rendering quality without guidance |
| FLUX.1 (ECLIPSE DINER) | Naive Guided ($k=1, \lambda=100$) | $n=1$ prob: $0.626 \pm 0.104$ | $n=16$ prob: $0.901 \pm 0.037$ | Severe reward hacking degrades $n=1$ below unguided |
| FLUX.1 (ECLIPSE DINER) | Guided ($k=8, \lambda=50$) | $n=1$ prob: $0.776 \pm 0.070$ | $n=16$ prob: $0.910 \pm 0.024$ | Takes 37–76s per image (vs. 11–23s for $k=1$) |
| FLUX.1 (ECLIPSE DINER) | **Guided Damped ($\sigma_{\mathrm{damp}}=0.1$, Ours)** | **$n=1$ prob: $0.826 \pm 0.029$** | **$n=16$ prob: $0.914 \pm 0.018$** | **Outperforms across all $n$ at $1/8$ particle cost** |

### Ablation Study
Ablations verifying the cross-mode selection probability $\tilde{p}_n^{(1)}$ on a 1D symmetric Gaussian mixture $\frac{1}{2}\mathcal{N}(5, 1) + \frac{1}{2}\mathcal{N}(-5, 1)$ with step reward $r(x) = \mathbf{1}_{x \ge 0}$ ($\lambda=5.0$, $M=1000$ groups) and across Best-of-$n$ budgets on `FLUX.1-dev` are summarized below:

| Config / Scaling | $n=1$ | $n=2$ | $n=4$ | $n=8$ | $n=16$ | Note |
|---|---|---|---|---|---|---|
| 1D GMM Step Reward: Theory $1 - (1/2)^n$ | $0.500$ | $0.750$ | $0.938$ | $0.996$ | $1.000$ | Closed-form prediction from Theorem 6 |
| 1D GMM Step Reward: Empirical $\tilde{p}_n^{(1)}$ | $0.506 \pm 0.032$ | $0.740 \pm 0.028$ | $0.931 \pm 0.016$ | $0.996 \pm 0.004$ | $1.000 \pm 0.000$ | Matches theory; confirms zero single-trajectory mode pull |
| FLUX.1 ECLIPSE: Unguided | $0.781 \pm 0.074$ | $0.857 \pm 0.032$ | $0.885 \pm 0.021$ | $0.899 \pm 0.014$ | $0.904 \pm 0.008$ | Steady improvement as Best-of-$n$ grows |
| FLUX.1 ECLIPSE: Naive Guided ($k=1$) | $0.626 \pm 0.104$ | $0.761 \pm 0.081$ | $0.840 \pm 0.054$ | $0.879 \pm 0.041$ | $0.901 \pm 0.037$ | Within-mode hacking drags down overall scores |
| FLUX.1 ECLIPSE: Guided ($k=8$) | $0.776 \pm 0.070$ | $0.851 \pm 0.033$ | $0.881 \pm 0.022$ | $0.897 \pm 0.020$ | $0.910 \pm 0.024$ | More particles only recover back to Unguided level |
| **FLUX.1 ECLIPSE: Guided Damped (Ours)** | **$0.826 \pm 0.029$** | **$0.863 \pm 0.024$** | **$0.887 \pm 0.022$** | **$0.904 \pm 0.020$** | **$0.914 \pm 0.018$** | **Damping suppresses distortion and synergizes with Best-of-$n$** |

### Key Findings
- **Plug-in bias occurs regardless of reward complexity, and multi-particle scaling hits a logarithmic wall**: Across double-well non-quadratic rewards, non-isotropic Gaussian mixtures, and FLUX.1 tasks (masked brightness, blueness channel excess, and learned ImageReward), naive $k=1$ guidance destroys semantic content (removing the welder to brighten a corner, washing out a fox's orange fur or an artist's candles into flat blue, or violating split-diorama constraints). Increasing particles to $k=8$ raises generation time by roughly $3.3\times$ yet remains inferior to the zero-cost reward damping schedule ($\sigma_{\mathrm{damp}} \in [0.05, 0.15]$).
- **Reward damping and Best-of-$n$ serve complementary, non-interchangeable roles**: On the 2D checkerboard, applying Best-of-$4$ alone boosts the mean reward from $0.764$ to $0.978$ but collapses the covariance trace to $0.107$ (far below the ground-truth $0.457$), indicating severe over-concentration within selected modes. Combining Best-of-$4$ with $\sigma_{\mathrm{damp}}=0.2$ simultaneously aligns both the mean reward ($0.920$) and covariance trace ($0.429$) with the analytic tilt ($0.914$ and $0.457$).
- **Deterministic flow map reward guidance (FMRG) shares the single-endpoint failure and exhibits a $\sigma=\pi^2$ crossover**: Appendix E proves that backpropagating through the deterministic probability flow ODE (FMRG) avoids mean overshoot but still contracts terminal covariance exponentially as $\sigma e^{-2\pi\lambda\sqrt{\sigma}}$ (hacking even more aggressively than $k=1$ plug-in when $\sigma < \pi^2$), and cannot be corrected by any scalar schedule $\lambda_t$ due to mismatched drift coefficients.

## Highlights & Insights
- **Paradigm-shifting attribution of reward hacking**: Refutes the widespread belief that reward hacking is merely an artifact of over-parameterized neural reward models, proving that taking $\nabla \log$ of a finite-sample average of the Doob $h$-function inherently causes exponential variance collapse and mean overshoot even for Gaussian targets and quadratic rewards.
- **Elegant $\sqrt{\log k}$ sub-Gaussian maximal bound**: By expressing the difference between the $k$-particle and $1$-particle plug-in drifts as a softmax-weighted Gaussian noise average bounded by $\mathbb{E}[\max_{1\le i\le k}\langle v, \epsilon^{(i)}\rangle] \le \sqrt{2\log k}$, the paper cleanly explains why brute-force Monte Carlo scaling fails to rescue reward guidance.
- **Drop-in, zero-compute damping schedule**: The closed-form schedule $\lambda_t$ introduces only a single scalar hyperparameter $\sigma_{\mathrm{damp}}$ and requires no additional inner-loop forward passes, making it immediately transferable to any diffusion or flow-matching guidance pipeline using Tweedie lookahead, GLASS flows, or stochastic flow maps.

## Limitations & Future Work
- **Theoretical assumptions**: The exact closed-form bias formulas and the damping schedule $\lambda_t$ are derived under Gaussian or Gaussian-mixture targets, quadratic rewards, and the memoryless noise schedule; for highly non-Gaussian data manifolds and nonlinear semantic rewards, a scalar $\sigma_{\mathrm{damp}}$ provides only an isotropic approximation.
- **Inapplicability of scalar damping to FMRG**: As proved in Appendix E, deterministic flow map reward guidance (FMRG) produces mismatched bias coefficients on the $(x - t\mu)$ and $(\mu - a)$ terms, meaning no scalar schedule $\lambda_t$ can simultaneously match the analytic mean and covariance.
- **Future directions**: Extending the finite-sample plug-in bias analysis to non-quadratic rewards and broader KL-regularized reinforcement learning problems, as well as applying reward damping to preference fine-tuning, controlled molecular design, and constrained protein generation.

## Related Work & Insights
- **vs Asymptotic consistency of plug-in guidance (Potaptchik et al.)**: Prior work proved that the $k$-particle plug-in estimator of the Doob $h$-transform converges to exact guidance as $k \to \infty$; this paper provides the missing non-asymptotic finite-$k$ characterization, showing that bias decays only as $\sqrt{\log k}$ and systematically produces overly aggressive guidance.
- **vs Flow Map Reward Guidance (FMRG, Huang et al.)**: FMRG backpropagates reward gradients through the deterministic probability flow ODE; this paper proves that FMRG and $k=1$ plug-in guidance share the exact same algebraic structure as single-endpoint surrogates, suffering from identical cross-mode blindness and exponential covariance contraction.
- **vs Empirical CFG weight schedulers (Wang et al.)**: Empirical studies found that monotonically increasing guidance schedules improve classifier-free guidance (CFG); this paper derives a closed-form monotonically increasing schedule $\lambda_t$ from posterior variance evolution under the Doob $h$-transform, providing a rigorous theoretical foundation for early-damped schedules.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First rigorous mathematical derivation of within-mode reward hacking and cross-mode blindness from finite-particle plug-in estimation, complete with a $\sqrt{\log k}$ Wasserstein bound and closed-form damping schedule.
- Experimental Thoroughness: ⭐⭐⭐⭐ Spans analytic Gaussian mixtures, exact rejection-sampled 2D checkerboards, and 12B FLUX.1-dev experiments across analytic, learned preference, and VLM rewards, tightly validating every theoretical claim.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear progression from motivating questions to unimodal theorems, multimodal theorems, and zero-cost fixes, pairing rigorous stochastic calculus proofs with clear geometric intuition.
- Value: ⭐⭐⭐⭐⭐ Pinpoints the fundamental bottleneck of inference-time reward guidance and delivers a zero-overhead drop-in schedule that substantially improves guided generation fidelity.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Hierarchical Variational Policies for Reward-Guided Diffusion](https://en.papernotes.org/NeurIPS2026/image_generation/hierarchical_variational_policies_for_reward_guided_diffusion/)
- [\[NeurIPS 2026\] Reward Score Matching: Unifying Reward-based Fine-tuning for Flow and Diffusion Models](reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m.md)
- [\[ICLR 2026\] Sample Reward Soups: Query-efficient Multi-Reward Guidance for Text-to-Image Diffusion Models](../../ICLR2026/image_generation/sample_reward_soups_query-efficient_multi-reward_guidance_for_text-to-image_diff.md)
- [\[ECCV 2026\] Momentum Guidance: Plug-and-Play Guidance for Flow Models](https://en.papernotes.org/ECCV2026/image_generation/momentum_guidance_plug-and-play_guidance_for_flow_models/)
- [\[NeurIPS 2026\] Temporal Alignment Guidance: On-manifold Sampling in Diffusion Models](temporal_alignment_guidance_on-manifold_sampling_in_diffusion_models.md)

</div>

<!-- RELATED:END -->

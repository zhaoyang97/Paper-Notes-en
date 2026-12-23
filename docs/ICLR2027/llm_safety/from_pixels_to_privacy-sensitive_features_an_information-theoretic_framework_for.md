---
title: >-
  [Paper Note] From Pixels to Privacy-Sensitive Features: An Information-Theoretic Framework for Reconstruction Bounds
description: >-
  [ICLR 2027][Safety][Differential Privacy] A modular rate-distortion framework combining a priori DP-SGD mutual-information accounting with finite-sample orthogonal-block entropy bounds to lower-bound pixel and LPIPS reconstruction error against arbitrary informed attacks.
tags:
  - ICLR 2027
  - Safety
  - Differential Privacy
  - Data Reconstruction Bounds
  - Rate-Distortion Theory
  - LPIPS
date: 2026-12-19
content_hash: 844cc63c43b032ac
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/from_pixels_to_privacy-sensitive_features_an_information-theoretic_framework_for/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/from_pixels_to_privacy-sensitive_features_an_information-theoretic_framework_for/) for clean math rendering, diagrams, and cross-venue search.

# From Pixels to Privacy-Sensitive Features: An Information-Theoretic Framework for Reconstruction Bounds

**Conference**: ICLR 2027  
**arXiv**: [2610.13768](https://arxiv.org/abs/2610.13768)  
**OpenReview**: [https://openreview.net/forum?id=SRoOGSmAlw](https://openreview.net/forum?id=SRoOGSmAlw)  
**Code**: [https://github.com/h-0-0/info_reconstruction_bound](https://github.com/h-0-0/info_reconstruction_bound)  
**Area**: Safety  
**Keywords**: Differential Privacy, Reconstruction Lower Bounds, Rate-Distortion Theory, Conditional Mutual Information, LPIPS Perceptual Privacy  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/from_pixels_to_privacy-sensitive_features_an_information-theoretic_framework_for/](https://en.papernotes.org/ICLR2027/llm_safety/from_pixels_to_privacy-sensitive_features_an_information-theoretic_framework_for/)  

## TL;DR
This paper introduces a modular information-theoretic framework that combines an a priori DP-SGD trajectory leakage bound with a finite-sample lower confidence bound on representation entropy via rate-distortion theory, yielding expected reconstruction distortion lower bounds in both pixel space and LPIPS feature space that hold against arbitrary biased attacks and remain non-trivial even at $\varepsilon > 10$.

## Background & Motivation
Differentially private stochastic gradient descent (DP-SGD) reports privacy through abstract $(\varepsilon, \delta)$ parameters, yet these numbers do not directly answer the operational question practitioners face when deploying models on sensitive data: how accurately can an adversary reconstruct an individual training record? This gap becomes acute whenever membership in the training set is already known or whenever preserving model utility forces practitioners into large privacy budgets ($1 < \varepsilon \le 10$ or $\varepsilon > 10$), regimes where current practice relies on heuristic rules of thumb and empirical attacks rather than formal pre-training guarantees.

Existing reconstruction bounds suffer from structural limitations on both sides of the problem. Probability-based guarantees such as Reconstruction Robustness (ReRo; Balle et al., 2022; Hayes et al., 2023; Kaissis et al., 2023) bound the probability of recovering a target within a distortion threshold $\eta$. While well suited to discrete secrets where near-exact recovery is the harm, threshold probabilities do not naturally capture harmful partial reconstruction of images, and prior instantiations typically rely on analytic prior assumptions rather than finite-sample confidence bounds. Meanwhile, estimation-theoretic expected-error bounds built on Fisher information or Hammersley–Chapman–Robbins inequalities (Guo et al., 2022; Chaudhuri et al., 2024) are deployable only for unbiased reconstructors, excluding attacks that exploit the data prior; even the sample-based van Trees bound (Maeng et al., 2023) produces only a point estimate that attacks can breach and perturbs the training inputs directly. Moreover, pixel-wise MSE poorly reflects perceptual identity leakage, and no prior work establishes a reconstruction lower bound measured directly in LPIPS perceptual space.

The authors reframe reconstruction hardness around two decoupled quantities: how many bits of information about a record the training mechanism reveals, and how much uncertainty the population distribution inherently holds in an analyst-chosen representation. **Core idea: combine a schedule-only conditional mutual information upper bound for DP-SGD with a finite-sample, orthogonal-block differential entropy lower confidence bound through the Shannon lower bound of rate-distortion theory, producing representation-flexible expected distortion lower bounds that hold against every informed, possibly biased reconstruction rule.**

## Method

### Overall Architecture
The framework targets the standard informed-adversary threat model of DP-SGD: the adversary knows the model architecture, training algorithm, hyperparameters, population distribution $P_x$, and all non-target training records $X^{-i}$, observes the full noisy parameter trajectory $\theta_{0:T}$, and may apply any measurable, possibly randomized and biased reconstruction rule $\hat{z}_i^\Psi = g(\theta_{0:T}, X^{-i})$. The architecture cleanly separates mechanism leakage from source uncertainty. On the mechanism branch, an a priori leakage accountant computes a per-sample conditional mutual information upper bound $\gamma$ solely from the DP-SGD sampling rates and noise multipliers $(q_t, \sigma_t)_{t=1}^T$ before training starts. On the source branch, an analyst selects an admissible representation $\Psi$ (such as raw pixels or frozen LPIPS features), adds analytical Gaussian dither to make differential entropy well defined, calibrates an orthogonal block rotation and reference trace $\mathrm{tr}\,\hat{\Sigma}_\Psi$ on a held-out split $D_\perp$, and computes a simultaneous finite-sample entropy lower confidence bound $\bar{h}_{\mathrm{LB}}(k)$ across a candidate grid on an estimation split $D_{\mathrm{est}}$. Finally, a dithered representation-space rate-distortion converse merges $\gamma$ and $\bar{h}_{\mathrm{LB}}(k)$ and maximizes over the grid to report the reconstruction ratio lower bound $\rho_\Psi^\star$ normalized by the optimal prior-only guess (the prior mean), where $\rho_\Psi^\star = 1$ means no improvement over the prior.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["DP-SGD Schedule (q_t, σ_t)<br/>& Representation Ψ"] --> B["A Priori Leakage Accountant<br/>Dominating-pair KL sum → γ"]
    A --> C["Orthogonal Block Tightening<br/>Hadamard-eigenbasis rotation U on D_⊥"]
    C --> D["Finite-Sample Entropy LCB<br/>Plug-in estimator + dual margins on D_est"]
    B --> E["Dithered Rate-Distortion Bound<br/>Shannon lower bound & grid optimization"]
    D --> E
    E --> F["Expected Reconstruction Ratio Bound ρ*_Ψ<br/>(Pixel Space / LPIPS Feature Space)"]
```

### Key Designs

**1. A Priori Leakage Accountant: Bounding trajectory CMI purely from sampling rates and noise multipliers**

To control what an informed adversary can extract from the entire parameter trajectory $\theta_{0:T}$, the framework requires a rigorous upper bound on the per-sample conditional mutual information $\gamma_i := I(x_i; \theta_{0:T} \mid X^{-i})$ that requires neither trained weights nor parameter counts. Applying the chain rule of mutual information decomposes trajectory leakage into per-step increments. Conditioned on past iterates, non-target records, and non-target minibatch indices, each Poisson-subsampled DP-SGD step reduces to a Bernoulli-gated Gaussian channel carrying the target's clipped gradient.

Using the golden formula for mutual information with the target-absent pure-noise distribution as the reference, each step's mutual information is upper-bounded by the worst-case KL divergence over unit-norm clipped gradients. By the one-dimensional dominating-pair theorem for the Poisson-subsampled Gaussian mechanism (Mironov et al., 2019), this high-dimensional divergence collapses to an exact 1D integral:

$$\gamma \le \frac{1}{\ln 2}\sum_{t=1}^{T} D_{\mathrm{KL}}\!\left((1-q_t)\mathcal{N}(0,\sigma_t^2)+q_t\mathcal{N}(1,\sigma_t^2)\;\Big\|\;\mathcal{N}(0,\sigma_t^2)\right)$$

Each per-step term is precisely the expectation of the privacy-loss random variable used in PRV accounting. Because it depends solely on $(q_t, \sigma_t)$—independent of clipping norm $C$, architecture, and dimension—the leakage budget $\gamma$ can be computed before training via 1D quadrature, audited retrospectively from published schedules, and summed linearly across multiple runs such as hyperparameter sweeps.

**2. Orthogonal Block Tightening: Making high-dimensional entropy estimation tractable via Hadamard-eigenbasis rotations**

Applying the Shannon lower bound directly to tens of thousands of image pixels or LPIPS features fails for two reasons: estimating full high-dimensional differential entropy from finite samples is statistically infeasible, and anisotropic coordinate variances make the global bound loose. The authors resolve this by rotating the $m$-dimensional representation through an orthogonal matrix $U \in \mathbb{R}^{m\times m}$ and partitioning the coordinates into $N_k = m/k$ disjoint $k$-dimensional blocks $\Pi_b = \sqrt{N_k} P_b U$. Because orthogonal transformations preserve Euclidean norm exactly, the global expected squared reconstruction error equals the average of blockwise errors, allowing the rate-distortion bound to be applied in $k$ dimensions and combined via Jensen's inequality into a function of the block-averaged entropy $\bar{h}_U(k)$.

Specifically, they construct $U = m^{-1/2} H_m V^\top$, where $V$ is the covariance eigenbasis estimated on a disjoint calibration split $D_\perp$ and $H_m$ is a Hadamard matrix stored implicitly as a Kronecker product of small factors (when $D_\perp$ is small or for LPIPS features, $V^\top$ is replaced by a fixed random diagonal sign flip $D$ to obtain a data-free rotation). Decorrelating and then mixing all eigendirections with equal weight equalizes every block's variance to $\mathrm{tr}\,\Sigma_\Psi$ and pushes projections toward Gaussianity, where the Shannon lower bound is tight. The block size $k$ governs an explicit trade-off: smaller $k$ yields higher certifiable entropy per coordinate but charges every block the full leakage $\gamma/k$, whereas larger $k$ dilutes the leakage penalty at the cost of lower per-coordinate entropy. Jointly optimizing $(k, \nu_\Psi^2)$ over a pre-specified grid $\mathcal{G}$ selects the tightest operating point.

**3. Finite-Sample Entropy LCB: Exploiting downward plug-in bias for dimension-free confidence margins**

Because the rate-distortion lower bound is monotonically increasing in $\bar{h}_U(k)$, any valid lower confidence bound on block-averaged entropy yields a conservative reconstruction guarantee. Standard $k$-NN entropy estimators carry density-dependent bias of unknown sign, while existing two-sided finite-sample bounds for smoothed entropy must control bias and incur prefactors exponential in dimension, rendering them vacuous at realistic sample sizes.

The authors adopt the Gaussian-mixture plug-in estimator $\hat{h}_n$ of Goldfeld et al. (2020) and exploit its key one-sided property: its bias is deterministically downward ($\mathbb{E}[\hat{h}_n] \le \bar{h}_U(k)$) at every sample size $n$, so bias requires zero confidence margin. The remaining error splits into two controllable fluctuations. First, proving that relocating a single sample moves $\hat{h}_n$ by at most the binary entropy $H_b(1/n)$—regardless of block dimension $k$ or block count $N_k$—enables McDiarmid's inequality to deliver an $\tilde{O}(n^{-1/2})$ sampling margin $t_{\mathrm{MD}}$. Second, the Monte Carlo integration error of evaluating the mixture entropy has a known conditional variance bound, controlled via Cantelli's inequality with margin $t_{\mathrm{MC}}$. Applying a union bound across all $(k, \nu^2) \in \mathcal{G}$ permits post-estimation grid optimization while preserving simultaneous $1-\alpha$ coverage, provided $D_\perp$ (which fixes $U$ and $s$) and $D_{\mathrm{est}}$ are disjoint.

**4. Dithered Rate-Distortion Bound: Converting leakage and entropy into pixel and LPIPS error ratios**

Digital images lie on a finite-precision discrete grid, whereas the Shannon lower bound requires a continuous source with finite differential entropy. To bridge this gap without altering the training data or the adversary's view, the analysis adds independent zero-mean Gaussian dither $W_i \sim \mathcal{N}(0, s^2 I)$ strictly inside the proof to form $\tilde{z}_i^\Psi = \Psi(x_i) + W_i$. By the Markov chain $\tilde{z}_i^\Psi \to x_i \to \hat{z}_i^\Psi$ and data processing, $I(\tilde{z}_i^\Psi; \hat{z}_i^\Psi) \le \gamma_i$. Applying the Shannon lower bound to the dithered representation and then subtracting the exact dither squared error $ks^2$ (valid because dither is zero-mean and independent of the reconstruction error) recovers a bound on the clean representation error.

To compare protection across datasets and representations, the error is normalized by the optimal prior-only guess—the prior mean, with error $\mathrm{RMSE}_{\mathrm{prior}}(\Psi) = \sqrt{\mathrm{tr}\,\Sigma_\Psi}$—defining the reconstruction ratio $\rho_\Psi(g) := \sqrt{\mathbb{E}\|z_i^\Psi - \hat{z}_i^\Psi\|^2} / \mathrm{RMSE}_{\mathrm{prior}}(\Psi)$. Combining the blockwise entropy LCB $\bar{h}_{\mathrm{LB}}(k)$ with grid maximization yields the deployable finite-sample guarantee:

$$\rho_\Psi(g) \ge \max_{(k,\nu^2)\in\mathcal{G}} \left(\frac{k}{2\pi e\,\mathrm{tr}\,\hat{\Sigma}_\Psi}\,2^{2(\bar{h}_{\mathrm{LB}}(k)-\gamma)/k} - \nu^2\right)_+^{1/2}$$

where $\nu^2 = ks^2/\mathrm{tr}\,\hat{\Sigma}_\Psi$ is the normalized dither cost. Setting $\Psi = \mathrm{id}$ yields the pixel-space bound $\rho_{\mathrm{px}}^\star$, while setting $\Psi = \Psi_{\mathrm{LPIPS}}$ (concatenated, spatially scaled, weighted AlexNet feature maps whose squared Euclidean distance equals LPIPS) yields the first reconstruction lower bound measured directly in LPIPS perceptual space—reusing the exact same leakage $\gamma$.

## Key Experimental Results

### Main Results
Across MNIST ($d=784$), CIFAR-10 ($d=3{,}072$), CelebA ($d=12{,}288$), and ImageNette ($d=49{,}152$), models are trained with Poisson-subsampled DP-SGD (expected batch size 1024, 100 epochs, $C=1$, $\delta = n_{\mathrm{train}}^{-1.1}$, 3 seeds, GroupNorm, augmentation multiplicity 4, and EMA weight averaging). The table pairs test accuracy with the pre-training 95%-confidence pixel and LPIPS reconstruction lower bounds (LPIPS is omitted on ImageNette because LPIPS features were trained on ImageNet):

| $\varepsilon$ | MNIST acc / $\rho_{\mathrm{px}}^\star$ / $\rho_{\mathrm{LPIPS}}^\star$ | CIFAR-10 acc / $\rho_{\mathrm{px}}^\star$ / $\rho_{\mathrm{LPIPS}}^\star$ | CelebA acc / $\rho_{\mathrm{px}}^\star$ / $\rho_{\mathrm{LPIPS}}^\star$ | ImageNette acc / $\rho_{\mathrm{px}}^\star$ |
|---------------|-----------------------------------------------------------------------|--------------------------------------------------------------------------|------------------------------------------------------------------------|---------------------------------------------|
| 1 | 0.313 / 0.907 / 0.908 | 0.187 / 0.887 / 0.952 | 0.923 / 0.888 / 0.944 | 0.122 / 0.865 |
| 2 | 0.865 / 0.892 / 0.886 | 0.373 / 0.867 / 0.940 | 0.946 / 0.861 / 0.931 | 0.239 / 0.845 |
| 4 | 0.953 / 0.845 / 0.831 | 0.564 / 0.815 / 0.901 | 0.954 / 0.805 / 0.892 | 0.440 / 0.795 |
| 8 | 0.970 / 0.754 / 0.726 | 0.655 / 0.711 / 0.822 | 0.957 / 0.696 / 0.801 | 0.603 / 0.683 |
| 16 | 0.971 / 0.556 / 0.536 | 0.703 / 0.523 / 0.612 | 0.961 / 0.513 / 0.588 | 0.662 / 0.445 |
| 32 | 0.972 / 0.131 / 0.169 | 0.739 / 0.131 / 0.188 | 0.967 / 0.131 / 0.174 | 0.702 / 0.000 |
| 64 | 0.976 / 0.000 / 0.000 | 0.765 / 0.000 / 0.000 | 0.963 / 0.000 / 0.000 | 0.723 / 0.000 |
| Non-priv. | 0.989 / — / — | 0.905 / — / — | 0.971 / — / — | 0.779 / — |

### Ablation Study
To pinpoint where slack arises between the theoretical lower bound and strong attacks, the authors construct a reconstruction-optimized vector-quantizer codebook leaking $R=\gamma$ bits and evaluate the decomposition chain $\rho^\star \le \rho_{\mathrm{blk}} \le \rho_{\mathrm{cb}} \le \rho_{\mathrm{dpsgd}}$ on MNIST and CelebA, where $\rho_{\mathrm{blk}}$ charges each block only its actual leakage $\gamma_b$, $\rho_{\mathrm{cb}}$ is the optimal codebook decoder error, and $\rho_{\mathrm{dpsgd}}$ is the posterior-mean prior-aware attack of Hayes et al. (2023) on a linear gradient-exposing model over 100 held-out targets:

| Config (Dataset / Space / Bits) | Bound $\rho^\star$ | Per-Block $\rho_{\mathrm{blk}}$ | Codebook $\rho_{\mathrm{cb}}$ | Block-Charge Gap $\rho_{\mathrm{blk}}-\rho^\star$ | Rate-Distortion Gap $\rho_{\mathrm{cb}}-\rho_{\mathrm{blk}}$ | DP-SGD Attack ($q=1$ / $q=0.02,T=100$) |
|---------------------------------|--------------------|-----------------------------------|-------------------------------|---------------------------------------------------|---------------------------------------------------------------|----------------------------------------|
| CelebA / Pixel / $R=1$ | 0.760 | 0.858 | 0.862 | +0.098 | +0.004 | 0.920 / 0.970 (at $\gamma=0.72$) |
| CelebA / Pixel / $R=8$ | 0.374 | 0.641 | 0.651 | +0.267 | +0.010 | 0.768 / 0.840 (at $\gamma=8.01$) |
| CelebA / LPIPS / $R=1$ | 0.851 | 0.962 | 0.980 | +0.112 | +0.017 | 0.983 / 0.991 (at $\gamma=0.72$) |
| CelebA / LPIPS / $R=7$ | 0.506 | 0.839 | 0.862 | +0.333 | +0.023 | 0.911 / 0.975 (at $\gamma=8.01$) |
| MNIST / Pixel / $R=8$ | 0.397 | 0.658 | 0.691 | +0.261 | +0.032 | 0.848 / 0.921 (at $\gamma=8.01$) |
| MNIST / LPIPS / $R=7$ | 0.446 | 0.657 | 0.678 | +0.211 | +0.021 | 0.845 / 0.926 (at $\gamma=8.01$) |

### Key Findings
- **Non-trivial guarantees persist into the "weak" ($\varepsilon > 10$) regime**: At $\varepsilon=8$, pixel bounds $\rho_{\mathrm{px}}^\star$ stay between $0.68$ and $0.75$ across all four datasets. On CelebA at $\varepsilon=16$, test accuracy reaches $96.1\pm 0.3\%$ (within 1 point of the non-private baseline) while guaranteeing $\rho_{\mathrm{px}}^\star = 0.513$ and $\rho_{\mathrm{LPIPS}}^\star = 0.588$, and non-zero bounds survive even at $\varepsilon=32$ ($0.131\text{--}0.188$) on MNIST, CIFAR-10, and CelebA.
- **Blockwise over-charging explains most identifiable slack**: The gap from $\rho^\star$ to $\rho_{\mathrm{blk}}$ is $0.10\text{--}0.33$, isolating the penalty of charging every orthogonal block the full leakage $\gamma$ as the primary source of looseness. Once corrected to per-block leakage $\gamma_b$, the residual gap $\rho_{\mathrm{cb}} - \rho_{\mathrm{blk}}$ is at most $0.03$, confirming that the Shannon lower bound itself is nearly tight for natural image sources.
- **Mechanism-specific slack and modest confidence cost**: The remaining gap from $\rho_{\mathrm{cb}}$ to $\rho_{\mathrm{dpsgd}}$ reflects bit quality—a codebook invests every bit in minimizing distortion, whereas noisy clipped gradients spread information across all directions. At matched $\gamma$, Poisson subsampling ($q=0.02, T=100$) weakens the attack by up to $0.08$ in $\rho$ relative to a single full-batch step ($q=1$) by hiding target participation. Meanwhile, finite-sample confidence margins cost only $0.01\text{--}0.035$ in $\rho^\star$ at $\varepsilon=8,16$.
- **Population expectation vs. individual targets**: Mean attack errors stay strictly above the bound in every setting, while individual targets can fall below it ($9\%\text{--}40\%$ of targets at $\gamma \le 0.72$ bits, dropping to at most $3\%$ at $8.01$ bits), consistent with controlling population-average expected error rather than worst-case records.

## Highlights & Insights
- **Clean mechanism-source decoupling for pre-training calibration and auditing**: Separating the schedule-only leakage budget $\gamma$ from the representation-dependent entropy bound lets practitioners compute $\gamma$ once and evaluate reconstruction bounds across arbitrary representations $\Psi$, invert the bound to choose $\sigma$ before training, or audit published DP-SGD schedules retrospectively.
- **Turning plug-in estimation bias into a free safety margin**: Rather than fighting bias in high-dimensional smoothed entropy estimation—where two-sided finite-sample bounds explode exponentially with dimension—the authors leverage the Goldfeld plug-in estimator's deterministic downward bias and a dimension-independent $H_b(1/n)$ bounded-difference constant to obtain practical one-sided confidence bounds.
- **Internal analytical dither paired with Hadamard variance equalization**: Keeping Gaussian dither strictly inside the proof and subtracting $ks^2$ exactly avoids corrupting training inputs as in prior van Trees approaches. Combining PCA decorrelation with Hadamard mixing to equalize block variances and approximate Gaussianity is a general recipe transferable to privacy bounds on audio, tabular, or latent neural representations.

## Limitations & Future Work
- **Expectation guarantee and full-trajectory conservatism**: Because the bound controls expected distortion over $P_x$, it does not prevent accurate reconstruction of outlier records or vulnerable subpopulations. Assuming the adversary observes every noisy iterate $\theta_{0:T}$ is also conservative when only the final model $\theta_T$ is released.
- **Per-block leakage over-charging and i.i.d. constraints**: Charging every $k$-dimensional block the full $\gamma$ accounts for $0.10\text{--}0.33$ of slack, and the plug-in entropy estimator is inherently capped at $\log_2 n$ bits above dither entropy, limiting tightness at high leakage. Moreover, the i.i.d. assumption rules out cross-record preprocessing (such as dataset-wide normalization or BatchNorm), and following standard convention, hyperparameter-tuning runs are excluded from the reported $\gamma$ in the main experiments.
- **Promising extensions**: Future directions include tighter final-iterate leakage accounting (e.g., via privacy amplification or hidden-state analysis), conditioning both leakage and source entropy on auxiliary side information for stronger adversaries, extending to group-reconstruction bounds, and exploiting architecture-specific gradient structure at the cost of model independence.

## Related Work & Insights
- **vs. ReRo threshold-probability bounds (Balle et al., 2022; Hayes et al., 2023; Kaissis et al., 2023)**: ReRo bounds $\Pr[\text{error} \le \eta]$ (or exact recovery) using DP blow-up or $f$-DP trade-off functions and typically relies on analytic priors or point-estimated prior success rates. This paper bounds expected distortion normalized by the prior mean—better matching partial visual leakage—with explicit finite-sample confidence coverage over the empirical source, though it does not directly bound tail recovery probabilities of individual outliers.
- **vs. Fisher information / Cramér–Rao and van Trees expected-error bounds (Guo et al., 2022; Chaudhuri et al., 2024; Maeng et al., 2023)**: Deployable Fisher/HCRB bounds restrict attention to unbiased reconstructors and can be beaten by trivial prior-mean guesses; the van Trees bound of Maeng et al. incorporates an empirical prior but yields only a point estimate that attacks can violate and adds noise directly to inputs. Rate-distortion theory here covers all biased and randomized reconstructors, keeps $\rho_\Psi^\star \le 1$ by construction, and removes analytical dither exactly.
- **vs. Information-theoretic FL defenses and PAC Privacy (Tan et al., 2024; Xiao & Devadas, 2023)**: Tan et al. invoke an entropy-power inequality only as a heuristic defense regularizer without estimating high-dimensional source entropy or proving reconstruction lower bounds, while PAC Privacy estimates dataset-level mutual information via post-hoc simulation rather than computing a pre-training leave-one-out CMI bound for representation-specific distortion.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Unifies a priori DP-SGD CMI accounting, Hadamard-eigenbasis orthogonal blocking, and downward-biased finite-sample entropy LCBs into the first direct LPIPS reconstruction lower bound.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers four image benchmarks across the full privacy-utility spectrum, strong prior-aware attacks, and an insightful codebook slack decomposition; testing against stronger generative-prior attacks remains open.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear theoretical exposition, transparent data-splitting rules (Appendix F), and honest diagnosis of every source of slack.
- Value: ⭐⭐⭐⭐⭐ Delivers an immediately usable pre-training calibration and retrospective auditing tool that clarifies what practical DP-SGD budgets actually protect against image reconstruction.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] A Unified Framework for Adversary-Aware Differential Privacy Bounds](../../NeurIPS2026/llm_safety/a_unified_framework_for_adversary-aware_differential_privacy_bounds.md)
- [\[NeurIPS 2025\] Bits Leaked per Query: Information-Theoretic Bounds on Adversarial Attacks Against LLMs](../../NeurIPS2025/llm_safety/bits_leaked_per_query_information-theoretic_bounds_on_adversarial_attacks_agains.md)
- [\[ICLR 2027\] Tight End-to-End Accounting for Differentially Private Synthetic Data](tight_end-to-end_accounting_for_differentially_private_synthetic_data.md)
- [\[ICLR 2027\] Shift-Aware Score Transport for Privacy Auditing Without Retraining](shift-aware_score_transport_for_privacy_auditing_without_retraining.md)
- [\[ICLR 2027\] What Your Posts Reveal: A Benchmark and Agentic Framework for User-Level Privacy Leakage on Social Media](what_your_posts_reveal_a_benchmark_and_agentic_framework_for_user-level_privacy_.md)

</div>

<!-- RELATED:END -->

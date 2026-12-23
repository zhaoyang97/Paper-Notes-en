---
title: >-
  [Paper Note] Weighting Schedules Govern What and When Score-Based Generative Models Learn from Multimodal Data
description: >-
  [ICLR 2027][Learning Theory][Score-Based Generative Models] High-dimensional training dynamics analysis showing how effective SNR weighting around the speciation time governs mode direction, weight, and hierarchical feature acquisition in diffusion, flow matching, and masked discrete diffusion.
tags:
  - ICLR 2027
  - Learning Theory
  - Score-Based Generative Models
  - Weighting Schedules
  - Stochastic Interpolants
date: 2026-12-19
content_hash: 7112929cb9ac26d9
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/weighting_schedules_govern_what_and_when_score-based_generative_models_learn_fro/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/weighting_schedules_govern_what_and_when_score-based_generative_models_learn_fro/) for clean math rendering, diagrams, and cross-venue search.

# Weighting Schedules Govern What and When Score-Based Generative Models Learn from Multimodal Data

**Conference**: ICLR 2027  
**arXiv**: [2609.35322](https://arxiv.org/abs/2609.35322)  
**OpenReview**: [https://openreview.net/forum?id=i92p25UnbU](https://openreview.net/forum?id=i92p25UnbU)  
**Area**: Learning Theory  
**Keywords**: Score-Based Generative Models, Weighting Schedules, Stochastic Interpolants, Speciation Time, Training Dynamics  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/weighting_schedules_govern_what_and_when_score-based_generative_models_learn_fro/](https://en.papernotes.org/ICLR2027/learning_theory/weighting_schedules_govern_what_and_when_score-based_generative_models_learn_fro/)  

## TL;DR
Through an exact high-dimensional analysis of unbalanced and hierarchical Gaussian mixtures, this paper shows that a stochastic interpolant's effective signal-to-noise ratio (SNR) weighting—especially the mass placed near the speciation time—quantitatively dictates which multimodal features (mode directions, relative weights, and sub-mode hierarchies) are learned and on what timescales, with empirical validation on MNIST and human genome haplotypes.

## Background & Motivation
Transport-based generative models—encompassing Diffusion Models (DM) and Flow Matching (FM)—are unified under the Stochastic Interpolant (SI) framework, where a learned time-dependent drift transports Gaussian white noise to a target distribution. Prior statistical physics analyses of reverse-time sampling dynamics identified a narrow critical window dubbed the **speciation time** $t_s$: along a backward trajectory, the effective potential transitions from unimodal to multimodal precisely around $t_s$, committing each generated sample to a specific mode. However, those sampling analyses assume access to the exact optimal score function; they tell practitioners where to spend inference compute, but leave unanswered when and in what order a neural network actually acquires multimodal structure during finite-time training.

In practice, the noise schedule $(\alpha, \beta)$ and loss weighting schedule $w(t)$ govern which noise levels dominate optimization and have driven major empirical gains in sample quality and training efficiency (such as EDM, Min-SNR, and Rectified Flow time sampling). Although any strictly positive weighting $w(t)$ shares the exact score as its global minimizer under infinite training time and exact optimization, finite-step gradient descent at finite precision behaves very differently depending on $w(t)$. How weighting schedules control feature acquisition—particularly for distributions with imbalanced mode weights or multi-scale hierarchical modes—has remained largely heuristic and lacks a quantitative dynamical theory.

This paper attacks the problem by decomposing the time-integrated Denoising Score Matching (DSM) objective into fixed-SNR subproblems, solving the exact high-dimensional gradient-flow ODEs on two structured Gaussian Mixture Models (an unbalanced bimodal mixture $\mathcal{D}_1$ and a hierarchical quadrimodal mixture $\mathcal{D}_2$), and then lifting these single-time results back to full time-integrated pipelines via an effective SNR weighting $w_{\mathrm{eff}}(\Lambda)$. **Core idea: training dynamics is governed by the same speciation scale ($\Lambda(t_s) = O_d(1)$) as sampling—training at high SNR (Regime II) learns all mode directions on a common amplitude-insensitive timescale while leaving relative mode weights completely unlearned, whereas training near speciation acquires weights and directions jointly and separates directions into hierarchical timescales set by their amplitudes, meaning any SI pipeline's learning behavior is determined by how much of its effective SNR weight $w_{\mathrm{eff}}(\Lambda)$ sits near speciation.**

## Method

### Overall Architecture
The theoretical and empirical pipeline proceeds in three stages. First, the authors map arbitrary stochastic interpolants (covering DM, FM, and Masked Discrete Diffusion, MDLM) onto a shared dimensionless signal-to-noise ratio $\Lambda(t)$, extending the speciation time to generic $(\alpha, \beta)$ schedules. Second, at fixed $\Lambda(t)$, they analyze exact-capacity two-layer skip-connection score models on the unbalanced ($\mathcal{D}_1$) and hierarchical ($\mathcal{D}_2$) Gaussian mixtures, reducing the $d$-dimensional gradient flow to closed low-dimensional ODEs over order parameters and deriving a closed-form hierarchical growth rate $\lambda(\gamma)$. Third, they reparameterize time-integrated objectives into effective SNR weights $w_{\mathrm{eff}}(\Lambda)$ to contrast DM, FM, and MDLM, and test the resulting scaling predictions on ResNet denoisers for GMMs, unbalanced/tinted MNIST, and human genome haplotypes.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Target & SI Schedule<br/>(D1 Unbalanced / D2 Hierarchical / Real Data)"] --> B["Unified SNR & Speciation Scale<br/>Lambda(t)=alpha^2 d / Gamma_t, Lambda(t_s)=1"]
    B --> C["Exact Fixed-SNR Gradient Flow<br/>High-D dynamics reduced to order-parameter ODEs"]
    C -->|Regime II: Lambda=O(d)| D["Directions learned on shared scale<br/>Mode weight bias b stays frozen"]
    C -->|Speciation: Lambda=O(1)| E["Directions & weights learned jointly<br/>Hierarchical rates set by lambda(gamma)"]
    D --> F["Effective SNR Weighting w_eff(Lambda)<br/>Separates DM (1/Lambda) vs FM (sqrt(d)/Lambda^(3/2))"]
    E --> F
    F --> G["Time-Integrated Validation<br/>ResNet GMM / MNIST / HGD MDLM"]
```

### Key Designs

**1. Unified SNR and Speciation Scale: Extending Mode-Commitment Regimes to Generic Stochastic Interpolants**

Because different generative frameworks use incompatible time parameterizations (exponential schedules in variance-preserving diffusion versus linear schedules in flow matching), comparing weighting functions directly in time $t$ is misleading. For any stochastic interpolant $\bm{\mathrm{x}}_t = \alpha(t)\bm{\mathrm{x}}_0 + \beta(t)\bm{\xi}$, projecting the reverse-time probability flow ODE onto the mode direction $\bm{\mu}/\sqrt{d}$ shows that the shape of the effective potential $V_{\mathrm{eff}}(q)$ is controlled by a single scaling variable, the time-dependent signal-to-noise ratio:

$$\Lambda_t = \frac{\alpha^2(t)\,d}{\alpha^2(t)\sigma^2 + \beta^2(t)} = \frac{\alpha^2(t)\,d}{\Gamma_t}$$

For $\Lambda_t \ll 1$, the potential is purely quadratic and unimodal; for $\Lambda_t \gg 1$, it develops a linear cusp at the origin that commits trajectories to individual modes. Defining the speciation time uniformly via $\Lambda(t_s) \equiv 1$ (equivalently $\alpha(t_s)/\beta(t_s) \sim d^{-1/2}$ for $d \gg 1$) recovers $t_s \sim \frac{1}{2}\log d$ for standard diffusion while showing that linear Flow Matching concentrates speciation right against the noise endpoint, $1 - t_s \sim d^{-1/2}$. This shared $\Lambda$ coordinate provides the ruler needed to compare arbitrary schedules on equal footing.

**2. Exact Fixed-SNR Gradient Flow: Separating Regime II from Speciation-Time Feature Acquisition**

To isolate optimization dynamics from architectural misspecification, the authors analyze two-layer skip-connection score networks capable of representing the exact score of two canonical high-dimensional targets: for the unbalanced bimodal mixture $\mathcal{D}_1$ (mode weights $\omega$ and $1-\omega$), $\bm{\mathrm{s}}_{\bm{\theta}}(\bm{\mathrm{x}},t) = c\bm{\mathrm{x}} + \bm{\mathrm{w}}\tanh(\bm{\mathrm{w}}^T\bm{\mathrm{x}} + b)$ with learned weight readout $\rho = e^{2b}/(1+e^{2b})$; for the hierarchical quadrimodal mixture $\mathcal{D}_2$ (orthogonal directions $\bm{\mu}_1 \perp \bm{\mu}_2$ with squared norms $\kappa d$ and $(1-\kappa)d$), $\bm{\mathrm{s}}_{\bm{\theta}}(\bm{\mathrm{x}},t) = c\bm{\mathrm{x}} + \sum_{i=1,2}\bm{\mathrm{w}}_i\tanh(\bm{\mathrm{w}}_i^T\bm{\mathrm{x}})$. Using high-dimensional concentration and Stein's lemma, the $d$-dimensional population gradient flow closes exactly on a small set of summary statistics: the mode overlap $m = \bm{\mathrm{w}}^T\bm{\mu}/(\alpha d)$, orthogonal norm $q = \|\bm{\mathrm{w}}^{\perp}\|^2/(\alpha^2 d)$, skip coefficient $c$, and bias $b$.

Asymptotic analysis of these ODEs exposes a sharp regime split. Across all noise levels, the skip connection $c$ relaxes rapidly on $\tau = O_d(1)$ to capture the best unimodal Gaussian fit, while multimodal structure emerges on $\tau = O_d(d)$. Deep in Regime II ($\Lambda_t = O_d(d)$), the $\tanh$ argument diverges into a step function: on $\mathcal{D}_1$, the gradient on $b$ vanishes so the bias stays frozen at initialization and the imbalance $\omega$ is never learned, while on $\mathcal{D}_2$, both blocks obey identical $\kappa$-independent equations and are acquired simultaneously. Near speciation ($\Lambda_t = O_d(1)$), $c$ freezes at $-1/\Gamma_t$ and decouples the blocks: on $\mathcal{D}_1$, $m$ and $b$ destabilize jointly through a coupled $2\times 2$ linear system and converge together to the true direction and exact log-odds bias $b^* = \frac{1}{2}\log\frac{\omega}{1-\omega}$; on $\mathcal{D}_2$, each block experiences its own rescaled SNR $\gamma_i^2 = \kappa_i \Lambda_t \Gamma_t$, causing the weaker direction $\bm{\mu}_1$ to lag behind $\bm{\mu}_2$ by a factor $1/\kappa$ as $\kappa \to 0$.

Because the coupled $(m_i, q_i)$ flow has a drifting instantaneous growth rate at finite $\gamma_i$, the authors introduce a fixed-norm ansatz ($m_i^2 + q_i = 1$) that reduces each block to a 1D ODE $\dot{m}_i = d^{-1}\lambda(\gamma_i)m_i + O(m_i^3)$ with the closed-form rate:

$$\lambda(\gamma) = 4\gamma^2\big(1 - \theta_1(\gamma)\big) - 2\gamma^4\theta_2(\gamma)$$

where $\theta_1(\gamma) = \mathbb{E}_g[\tanh^2(\gamma g)]$ and $\theta_2(\gamma) = \mathbb{E}_g[(1-\tanh^2(\gamma g))(1-3\tanh^2(\gamma g))]$ for $g \sim \mathcal{N}(0,1)$. In the small-$\gamma$ limit, $\lambda(\gamma) = 4\gamma^2 - 6\gamma^4 + O(\gamma^6)$ reproduces the unconstrained $\tau_i \propto 1/\kappa_i$ scaling exactly and serves as a universal rescaling law for empirical training curves.

**3. Effective SNR Weighting $w_{\mathrm{eff}}(\Lambda)$: Explaining Time-Integrated Dynamics Across DM, FM, and MDLM**

Practical generative models train a single network over a continuous range of noise levels. Changing variables from $t \mapsto \Lambda$ folds the interpolant schedule $(\alpha, \beta)$ and explicit time weighting $w(t)$ into a single effective SNR weighting $w_{\mathrm{eff}}(\Lambda) = w(t(\Lambda))|\mathrm{d}t/\mathrm{d}\Lambda|$. Crucially, rewriting Flow Matching's velocity regression target $\bm{\xi} - \bm{\mathrm{x}}_0$ as noise prediction introduces an implicit Jacobian $1/\alpha^2(t) = 1/(1-t)^2$. Under uniform time sampling $w(t) \equiv 1$ and $\Lambda \ll d$, the three major SI families exhibit distinct low-SNR profiles:

$$w_{\mathrm{eff}}^{\mathrm{DM}}(\Lambda) \simeq \frac{1}{2\Lambda}, \qquad w_{\mathrm{eff}}^{\mathrm{FM}}(\Lambda) \simeq \frac{\sqrt{d}}{2\Lambda^{3/2}}, \qquad w_{\mathrm{eff}}^{\mathrm{MDLM}}(\Lambda) \simeq \frac{1}{\Lambda}$$

Viewed in log-SNR coordinates $u = \log\Lambda$, where the weight per decade is $\tilde{w}(u) = \Lambda w_{\mathrm{eff}}(\Lambda)$, both standard Diffusion and Masked Discrete Diffusion (MDLM, whose ELBO is strictly invariant to the masking schedule $\sigma(t)$) are **scale-free**, allocating equal mass to every SNR decade. By contrast, Flow Matching carries an extra $\sqrt{d/\Lambda}$ factor, placing $O_d(\sqrt{d})$ more weight at speciation $\Lambda = O_d(1)$ than Diffusion. Consequently, FM naturally behaves like speciation-dominated training (joint direction/weight acquisition and sharp hierarchical separation), whereas DM mixes Regime II and speciation dynamics. To isolate this mechanism experimentally without confounding implementation differences, the authors derive the exact time weight $w_{\mathrm{FM}\to\mathrm{DM}}(t) = e^{2t}/\sqrt{e^{2t}-1}$ that reproduces FM's effective SNR distribution inside a standard VP-SDE DSM ResNet run.

### Loss & Training
Theoretical derivations study continuous-time gradient flow on the population DSM loss $\mathrm{d}\bm{\theta}/\mathrm{d}\tau = -\nabla_{\bm{\theta}}\mathcal{L}_{\mathrm{DSM}}$, while numerical validation spans four setups:
- **Exact-score GMMs ($\mathcal{D}_1, \mathcal{D}_2$)**: Fixed single time $t \in \{0.5, t_s\}$, plain SGD (no momentum or weight decay, LR $10^{-1}$, batch size 512, $10^6$ steps, 20 seeds per configuration).
- **ResNet $\epsilon$-predictor on GMMs ($d=64$)**: 4 residual blocks (width 128, LayerNorm, SiLU, sinusoidal time embedding) trained on a VP-OU process over $t \sim \mathcal{U}(t_{\min}, 6.2)$ comparing Uniform DSM ($w(t)=1$) and FM-weighted DSM ($w(t) = e^{2t}/\sqrt{e^{2t}-1}$), plain SGD (LR $10^{-2}$, batch size 2048, $10^6$ steps), evaluated via 30-step Euler–Maruyama reverse SDE sampling ($5\times 10^4$ samples/step).
- **MNIST U-Net (imbalanced 3/6 and tinted 3/6)**: $\approx 1.08\times 10^6$-parameter U-Net trained with AdamW (LR $10^{-3}$, weight decay $10^{-2}$, batch size 128); 10,000 steps (5 seeds) for imbalanced 3/6 comparing 50-step reverse-SDE DSM vs. `dopri5`-sampled Conditional Flow Matching (CFM), and 2,000 steps (10 seeds) for tinted 3/6 CFM across $\alpha \in \{0.4,\dots,1.0\}$.
- **Human Genome Dataset (HGD, MDLM)**: 805-SNP binary haplotype sequences ($N=5{,}008$, 90/10 split) modeled by a 2-layer Transformer encoder ($d_{\mathrm{model}}=64$, 4 heads, $\approx 1.85\times 10^5$ parameters) with SUBS parameterization, log-linear masking schedule ($\sigma_{\min}=10^{-4}, \sigma_{\max}=20$), continuous-time ELBO loss, AdamW (peak LR $3\times 10^{-2}$, batch size 256, 100,000 steps, 4 seeds), and 30-step ancestral sampling.

## Key Experimental Results

### Main Results
As a theoretical and mechanistic study, the paper validates its predictions via training-dynamics trajectories and scaling-law collapses across four progressively complex regimes:

| Experiment & Dataset | Model & Objective | Tracked Metrics | Observed Dynamics & Agreement with Theory |
|---|---|---|---|
| Fixed-time exact score ($\mathcal{D}_1$, $\omega=0.8$, $d \in \{64,128,256\}$) | 2-layer $\tanh$ skip net, $t=0.5$ vs $t=t_s$ | Overlap $m$, skip $c$, mode weight $\rho$ | At $t=0.5$ (Regime II), $c$ converges in $O(1)$ and $m$ in $O(d)$, but weight stays frozen at $0.5$; at $t=t_s$, weight and $m$ rise jointly on $O(d)$ to $\omega=0.8$ and collapse across $d$ |
| Fixed-time exact score ($\mathcal{D}_2$, $d=1024$, $\kappa \in \{0.1,0.2,0.3\}$) | 2-branch $\tanh$ skip net, $t=0.5$ vs $t=t_s$ | Weak overlap $m_1$ vs strong overlap $m_2$ | At $t=0.5$, $m_1$ and $m_2$ evolve identically independent of $\kappa$; at $t=t_s$, $m_1$ lags behind $m_2$ and rescaling steps by $\lambda(\gamma_i)$ collapses all $\kappa$ and block curves |
| Integrated-loss ResNet ($\mathcal{D}_1, \mathcal{D}_2$, $d=64$) | 4-block FC ResNet, Uniform DSM vs FM-weighted DSM | Direction cosine similarity, positive fraction, $\bm{\mu}_1$ similarity | On $\mathcal{D}_1$, Uniform DSM first relaxes toward a nearly even split before converging to $0.8$, whereas FM-weighted DSM acquires direction and weight together; on $\mathcal{D}_2$ ($\kappa \in \{0.2,0.3,0.4\}$), FM weighting yields sharper separation that collapses under $\lambda(\sqrt{\kappa})$ |
| Complex real data (Unbalanced MNIST / Tinted MNIST / HGD) | U-Net (DSM & CFM, $\approx 1.08\mathrm{M}$ params); Transformer (MDLM, $\approx 0.185\mathrm{M}$ params) | Class fraction, digit/color overlap, Hungarian-matched PCA overlap | On tinted MNIST ($\alpha \in [0.4,1.0]$), digit learning is $\alpha$-independent while color onset spans nearly a decade and collapses via $\lambda(\alpha)$; on HGD, top 5 PCA directions emerge sequentially, with the first two multimodal PCs separated by nearly half a decade and collapsing via $\lambda(\sqrt{v_k})$ |

### Ablation Study
Controlled ablations isolate the causal impact of noise level, effective SNR weighting, mode separation, and multimodality:

| Control Axis | Compared Configs | Observed Behavior | Mechanistic Explanation |
|---|---|---|---|
| Fixed noise level (GMMs) | $t=0.5$ (Regime II) vs $t=t_s=\frac{1}{2}\log d$ (speciation) | Weight frozen at $0.5$ vs converges to $0.8$; no hierarchy vs $\kappa$-separated hierarchy | Saturation of $\tanh$ at high SNR kills both bias gradients and amplitude-dependent rates |
| Isolated weighting schedule (ResNet GMMs) | Uniform DSM ($w=1$) vs FM-weighted DSM ($w = e^{2t}/\sqrt{e^{2t}-1}$) | Transient even-split plateau vs joint convergence; milder vs sharper $\kappa$ separation | Identical network, VP-OU process, and sampler prove the shift is purely driven by $w_{\mathrm{eff}}(\Lambda)$ |
| Mode separation strength (Unbalanced MNIST) | Grayscale 3/6 ($\omega=0.8$), DSM vs CFM | Both acquire digit direction and class proportion within a single decade | Weaker mode separation shrinks the relevant SNR span, compressing the gap between DM and FM weightings |
| Multimodality boundary (HGD MDLM) | Leading 2 PCA axes (clearly multimodal) vs PCs 3–5 (no resolved modes) | PCs 1–2 collapse cleanly under $\lambda(\sqrt{v_k})$; collapse degrades for PCs 3–5 | The closed-form rate $\lambda(\gamma)$ relies on resolved multimodal amplitudes, which vanish on unimodal/continuous axes |

### Key Findings
- **High-SNR training has a structural blind spot**: Even with an exact-capacity score architecture, training purely in Regime II ($\Lambda = O_d(d)$) recovers every mode direction at the same rate regardless of amplitude, yet cannot learn mode relative weights no matter how long training runs.
- **Flow Matching's low-SNR tilt comes from its velocity Jacobian**: Although canonical FM uses uniform time weighting $w(t)=1$, translating velocity regression into noise prediction multiplies the loss by $1/(1-t)^2$, depositing $O_d(\sqrt{d})$ more weight per decade at speciation than standard Diffusion and making FM dynamics inherently speciation-dominated.
- **Scale-free objectives still exhibit sequential hierarchy**: MDLM's continuous-time ELBO is schedule-invariant with $w_{\mathrm{eff}}^{\mathrm{MDLM}}(\Lambda) \simeq 1/\Lambda$, placing it in the same scale-free class as standard Diffusion; nevertheless, because it still allocates mass across speciation, both Uniform DSM ResNets and HGD MDLM display clear hierarchical emergence.
- **The GMM scaling ansatz transfers quantitatively across modalities**: Substituting the color contrast $\alpha$ on tinted MNIST or the square-root explained variance $\sqrt{v_k}$ of multimodal PCA directions on binary human genome haplotypes into $\lambda(\cdot)$ accurately collapses empirical feature-onset curves.

## Highlights & Insights
- **Sampling-to-training duality via the speciation scale**: While prior work established that speciation time dictates when reverse-time trajectories commit to modes, this paper proves that the exact same $\Lambda = O_d(1)$ window is the primary channel through which structural information enters the network during training. This perspective unifies empirical SNR weighting heuristics (EDM, Min-SNR, logit-normal sampling) under a single dynamical principle.
- **Clean equal-SNR experimental control**: Comparing off-the-shelf DM and FM codebases typically confounds weighting with parameterization, forward processes, and ODE/SDE solvers. Deriving the exact matched weight $w_{\mathrm{FM}\to\mathrm{DM}}(t) = e^{2t}/\sqrt{e^{2t}-1}$ lets the authors reproduce FM's effective SNR profile inside the exact same VP-SDE ResNet, isolating the causal role of $w(t)$.
- **Actionable schedule design principle**: Reading the main theorem in reverse suggests that weighting schedules need not be inherited passively—practitioners can deliberately concentrate $w_{\mathrm{eff}}(\Lambda)$ around the speciation scales of targeted features to learn class proportions accurately or prioritize desired hierarchical structures under a fixed compute budget.

## Limitations & Future Work
- **Idealized analytical setting**: The exact ODE reduction assumes population loss (infinite samples), $d \to \infty$, and a hand-crafted two-layer $\tanh$ architecture tailored to Gaussian mixtures. In deep parameter-sharing networks (such as U-Nets or DiTs) trained on finite datasets, interactions across noise levels and memorization dynamics go beyond a simple superposition of fixed-SNR flows.
- **Scope boundaries on real data**: On unbalanced MNIST, weaker mode separation narrows the effective SNR range enough that out-of-the-box DSM and CFM become indistinguishable; on HGD, the $\lambda(\sqrt{v_k})$ collapse holds only for the first two visibly multimodal PCA components and breaks down on higher components lacking discrete mode structure.
- **Inverse schedule design left open**: The authors note that turning their analysis into an automated algorithm that tailors $w(t)$ to a target dataset's hierarchy under a fixed compute budget—and validating it on large-scale modern image, video, or discrete diffusion language models—remains future work.

## Related Work & Insights
- **vs Biroli et al. (2024), *Dynamical regimes of diffusion models***: They introduce the speciation time $t_s$ to characterize mode commitment during backward sampling with an exact score; this paper shifts the focus to gradient-descent training dynamics and generalizes the speciation criterion to arbitrary stochastic interpolants.
- **vs Wang & Pehlevan (2026), spectral bias in diffusion models**: They analyze sequential alignment along covariance eigendirections for a unimodal Gaussian target; this paper addresses non-Gaussian multimodal structure (mode weights and sub-mode hierarchies), uncovering weight-learning freezing in Regime II and speciation-driven hierarchical separation.
- **vs Aranguri & Insulla (2024) / Cui et al. (2024, 2025)**: Prior theoretical works study finite-sample optimality, ad-hoc schedules, or low-expressivity time encodings; this paper analyzes continuous-time integrated objectives across standard DM, FM, and MDLM pipelines via the unified effective weighting $w_{\mathrm{eff}}(\Lambda)$.
- **vs Karras et al. (2022) / Hang et al. (2023) / Esser et al. (2024)**: These empirical works demonstrate large gains from SNR-aware weighting and time sampling; this paper provides a first-principles explanation for why shifting mass toward the speciation SNR governs both what is learned and how fast.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First rigorous high-dimensional training-dynamics theory linking loss weighting schedules and speciation time to what multimodal features are learned and when.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Well-structured progression from exact ODEs and controlled ResNet comparisons to image and genomic discrete diffusion, though validation on large-scale modern generators (e.g., DiT on ImageNet) is still pending.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear physical intuition paired with rigorous derivations, transparent caveats, and comprehensive appendix details.
- Value: ⭐⭐⭐⭐⭐ Establishes a unified theoretical lens for comparing and designing weighting schedules across diffusion, flow matching, and discrete diffusion models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] When do data mixtures improve scaling laws? Insights from high-dimensional regression.](when_do_data_mixtures_improve_scaling_laws_insights_from_high-dimensional_regres.md)
- [\[ICLR 2027\] Inherent Trade-offs when Enforcing Correct Data Symmetries in Multi-head Self-attention](inherent_trade-offs_when_enforcing_correct_data_symmetries_in_multi-head_self-at.md)
- [\[NeurIPS 2026\] When Does LeJEPA Learn a World Model?](../../NeurIPS2026/learning_theory/when_does_lejepa_learn_a_world_model.md)
- [\[ICLR 2027\] Compositional Generalization in Autoregressive Models via Logit Composition](compositional_generalization_in_autoregressive_models_via_logit_composition.md)
- [\[ICLR 2027\] Benign Overfitting Does Not Occur in Diffusion Models](benign_overfitting_does_not_occur_in_diffusion_models.md)

</div>

<!-- RELATED:END -->

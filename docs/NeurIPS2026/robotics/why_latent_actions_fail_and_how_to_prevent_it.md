---
title: >-
  [Paper Note] Why Latent Actions Fail, and How to Prevent It
description: >-
  [NeurIPS 2026][latent action models] Addressing the vulnerability of latent action models to exogenous distractors like background motion in uncurated videos, this paper formulates latent action learning under Exogenous Block MDPs, theoretically uncovers two failure modes—future exogenous state leakage and encoder sensitivity amplification—and proves why exogenous-swap reconstruction and robust-target supervision restore action consistency across environments.
tags:
  - "NeurIPS 2026"
  - "latent action models"
  - "exogenous noise"
  - "exogenous block MDP"
  - "future information leakage"
  - "robot manipulation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/why_latent_actions_fail_and_how_to_prevent_it/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/why_latent_actions_fail_and_how_to_prevent_it/) for clean math rendering, diagrams, and cross-venue search.

# Why Latent Actions Fail, and How to Prevent It

**Conference**: NeurIPS 2026  
**arXiv**: [2605.20223](https://arxiv.org/abs/2605.20223)  
**OpenReview**: [https://openreview.net/forum?id=LWmFD8ITV8](https://openreview.net/forum?id=LWmFD8ITV8)  
**Code**: [https://github.com/jmleeluck/why-latent-actions-fail](https://github.com/jmleeluck/why-latent-actions-fail)  
**Area**: Robotics  
**Keywords**: latent action models, exogenous noise, exogenous block MDP, future information leakage, robot manipulation  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/why_latent_actions_fail_and_how_to_prevent_it/](https://en.papernotes.org/NeurIPS2026/robotics/why_latent_actions_fail_and_how_to_prevent_it/)  

## TL;DR
Addressing the vulnerability of latent action models to exogenous distractors like background motion in uncurated videos, this paper formulates latent action learning under Exogenous Block MDPs, theoretically uncovers two failure modes—future exogenous state leakage and encoder sensitivity amplification—and proves why exogenous-swap reconstruction and robust-target supervision restore action consistency across environments.

## Background & Motivation
Latent action models (LAMs) offer a promising unsupervised paradigm for learning manipulation priors from unlabeled videos by compressing frame-to-frame visual transitions into compact latent representations. This capability is pivotal for embodied AI and robotics, where collecting teleoperated expert demonstrations with fine-grained action annotations remains prohibitively expensive and difficult to scale.

However, in large-scale in-the-wild video datasets, consecutive observations inherently reflect not only the agent's controllable internal state transitions, but also irrelevant exogenous variations such as moving background objects, illumination fluctuations, and passive camera motion. Prior empirical studies indicate that standard reconstruction-based LAM objectives suffer severe degradation in these scenarios: latent actions tend to capture dominant exogenous distractors rather than genuine physical interventions, and in egocentric setups they often prioritize camera ego-motion over end-effector contacts, fatally misleading downstream vision-language-action (VLA) and world model training. While recent heuristic remedies—such as incorporating weak action labels, optical flow constraints, or multi-view consistency—have demonstrated empirical promise, the literature lacks a unified theoretical framework explaining precisely how exogenous noise corrupts latent action representations and why these auxiliary objectives prove effective.

This work addresses these challenges by moving beyond simple additive residual models in controlled Markov processes to formulate latent action learning under the Exogenous Block Markov Decision Process (Ex-BMDP) framework, where state spaces are strictly factored into endogenous and exogenous components. **Core idea: by extending latent action models to the Ex-BMDP framework, the paper mathematically proves that minimizing the standard reconstruction objective inevitably forces latent actions to leak exogenous information from future frames as an uninformative prediction shortcut, while demonstrating that exogenous-swap reconstruction (which provably recovers Canonical Correlation Analysis) and robust-target supervision strictly bound and enforce latent action consistency across exogenous states.**

## Method

### Overall Architecture
The theoretical and practical framework builds upon the Exogenous Block Markov Decision Process (Ex-BMDP). The latent environmental state space is explicitly decoupled into endogenous control states and exogenous distractor states, $\mathcal{X} = \mathcal{S} \times \Xi$, mapped to high-dimensional observations via $o = h(s, \xi)$. An inverse dynamics model (IDM) $\psi_{\mathrm{IDM}}$ extracts latent action $z$ from observation pairs $(o, o')$, while a forward dynamics model (FDM) $\psi_{\mathrm{FDM}}$ reconstructs the subsequent observation $\hat{o}'$ conditioned on $(o, z)$. The framework rigorously analyzes the two fundamental failure mechanisms of vanilla reconstruction and formalizes two complementary auxiliary objectives that provably enforce cross-environment latent action invariance.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Dual Environment Inputs<br/>Endogenous s Action a Exogenous ξ"] --> B["Observation Map & Sensitivity Control<br/>o=h(s,ξ) Suppress Exogenous Sensitivity"]
    B --> C["Vanilla Reconstruction Bottleneck<br/>z=IDM(o,o') Induces Future Exogenous Leakage"]
    C --> D["Exogenous-Swap Reconstruction Branch<br/>Cross-Exogenous z~=IDM(o~,o~') Recovers CCA"]
    C --> E["Robust-Target Prediction Branch<br/>Supervise with Action or Optical Flow Targets"]
    D --> F["Downstream Control & Policy Alignment<br/>Eliminate Shortcut & Restore Ground-Truth Action"]
    E --> F
```

### Key Designs

**1. Ex-BMDP Additive Dynamics and Proof of Future Exogenous Leakage**

To formally analyze action-irrelevant variations, the state space is decomposed into an endogenous state space $\mathcal{S}$ governing agent dynamics and an independent exogenous state space $\Xi$. Under mild tractability conditions, observation differences decouple additively into controllable state-driven effects $q_\xi = \phi_\xi(a) = h(s', \xi) - h(s, \xi)$ and pure exogenous state switches $\varepsilon = h(s', \xi') - h(s', \xi)$, yielding $o' - o = q_\xi + \varepsilon$. The theoretical analysis proves that whenever the exogenous noise $\varepsilon$ is non-degenerate in observation space (exhibiting positive definite covariance), no global minimizer of the standard reconstruction objective $\mathcal{L}_{\mathrm{LAM}} = \mathbb{E}[\|o' - \hat{o}'\|_2^2]$ admits a latent action independent of the future exogenous state $\xi'$. Because the forward model $\psi_{\mathrm{FDM}}$ must predict $o'$ from $(o, z)$ while $\xi'$ is strictly observable only in $o'$, the optimization forces $z = Co + Do'$ to act as an information shortcut, directly funneling future exogenous textures into the decoder and depleting the latent space capacity needed for true action dynamics.

**2. Visual Encoder Exogenous Sensitivity and Noise Energy Bound**

To identify the structural factors governing the severity of exogenous interference, the conditional second moment of noise is decomposed into the environmental switching probability $\mathbb{P}[\xi' \neq \xi \mid s']$ and the representation sensitivity to exogenous variations. Defining the exogenous sensitivity of observation map $h$ at endogenous state $s$ as:

$$\delta_h(s) = \sup_{\xi, \tilde{\xi} \in \Xi} \|h(s, \tilde{\xi}) - h(s, \xi)\|^2$$

the expected noise energy obeys the upper bound $\mathbb{E}[\|\varepsilon\|^2 \mid s'] \le \mathbb{P}[\xi' \neq \xi \mid s'] \delta_h(s')$. This mathematically formalizes why training LAMs directly on raw pixel spaces leads to severe action degradation: raw pixel representations have exceedingly high sensitivity to background distractors. Conversely, leveraging representations with low exogenous sensitivity $\delta_h$—such as pre-trained self-supervised DINOv2 encoders or exponential moving average (EMA) encoders—dramatically diminishes the effective exogenous energy entering the dynamics model.

**3. Exogenous-Swap Reconstruction and Equivalence to Canonical Correlation Analysis**

To sever the shortcut path where FDM exploits future exogenous cues via $z$, the paper formulates the exogenous-swap reconstruction objective ($\mathcal{L}_{\text{X-exo}}$). Given synchronized transition pairs observed under two distinct exogenous states $\xi$ and $\tilde{\xi}$, generating $(o, o')$ and $(\tilde{o}, \tilde{o}')$, the objective is defined as:

$$\mathcal{L}_{\text{X-exo}}(\theta) = \mathbb{E}\left[ \left\| o' - \psi_{\mathrm{FDM}}(o, \tilde{z}) \right\|^2 \right], \quad \tilde{z} = \psi_{\mathrm{IDM}}(\tilde{o}, \tilde{o}')$$

Under standard whitening assumptions, minimizing $\mathcal{L}_{\text{X-exo}}$ is mathematically proven to be equivalent to Canonical Correlation Analysis (CCA) between transition vectors $u = q_\xi + \varepsilon$ and $\tilde{u} = q_{\tilde{\xi}} + \tilde{\varepsilon}$. Because endogenous action-induced changes are shared across both observations while exogenous noise realizations are mutually independent, CCA's optimal singular value decomposition preserves the shared top canonical directions corresponding to genuine action control, while completely suppressing viewpoint- or background-specific noise.

**4. Bound on Latent Action Mismatch under Robust-Target Supervision**

For single-stream video settings where synchronized multi-view data is inaccessible, the paper establishes the robust-target supervision theory. A target label $y(o, o')$ is defined as $\eta$-robust to exogenous variation if $\|y(o, o') - y(\tilde{o}, \tilde{o}')\|^2 \le \eta$ across distinct exogenous states (e.g., ground-truth actions with $\eta = 0$, or optical flow estimates with small $\eta$). When optimizing the auxiliary objective $\mathcal{L}_{\xi\text{-robust}} = \mathbb{E}[\|y(o, o') - W \psi_{\mathrm{IDM}}(o, o')\|^2]$, and assuming $W$ has full column rank, the expected mismatch between latent actions across exogenous states is bounded by:

$$\mathbb{E}\left[ \|z - \tilde{z}\|_2^2 \right] \le \frac{6 \mathcal{L}_{\xi\text{-robust}}(\theta_{\mathrm{IDM}}, W; y) + 3\eta}{\sigma_W^2}$$

where $\sigma_W > 0$ is the smallest singular value of $W$. This inequality formally proves that minimizing prediction errors on exogenous-invariant targets explicitly squeezes the discrepancy between latent actions across distractor conditions, enforcing structural consistency without requiring dense manual labels.

### Loss & Training
In practical nonlinear implementations, the inverse model $\psi_{\mathrm{IDM}}$ combines convolutional and MLP layers followed by vector quantization (VQ-VAE), while the forward model $\psi_{\mathrm{FDM}}$ uses a convolutional UNet architecture. The total training objective integrates the standard reconstruction error with auxiliary consistency losses:

$$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{LAM}} + \lambda_{\text{X-exo}} \mathcal{L}_{\text{X-exo}} + \lambda_{\text{robust}} \mathcal{L}_{\xi\text{-robust}}$$

Hyperparameters are configured with $\lambda_{\text{X-exo}} = 1.0$ and action supervision weight $\lambda_{\text{act}} = 1.0$. Remarkably, supervising with as little as 1% ground-truth action labels provides sufficient gradient signals via $\mathcal{L}_{\xi\text{-robust}}$ to tightly constrain cross-exogenous action consistency.

## Key Experimental Results

### Main Results
The framework is rigorously validated on the Bridge V2 real-world robot manipulation benchmark (evaluating end-effector translation prediction and future leakage diagnostics), the Distracting Control Suite (evaluating downstream reinforcement learning control return), and a controlled grid-world dataset.

On Bridge V2, models are evaluated using a linear probe for end-effector translation error (Trans. NMSE) and the future leakage diagnostic $\Delta\text{PSNR} = \text{PSNR}(\hat{o}', \tilde{o}') - \text{PSNR}(\hat{o}', o')$. A positive $\Delta\text{PSNR}$ indicates that the model preferentially reproduces the swapped future distractor frame (demonstrating severe leakage), whereas negative values verify that the model correctly enforces true endogenous dynamics.

| Model Configuration | Trans. NMSE ↓ | Target Recon. $\text{PSNR}(\hat{o}', o')$ ↑ | Leakage Recon. $\text{PSNR}(\hat{o}', \tilde{o}')$ ↓ | Leakage Metric $\Delta\text{PSNR}$ ↓ | 95% Confidence Interval |
|---|---|---|---|---|---|
| Vanilla Recon. $\mathcal{L}_{\mathrm{LAM}}$ (Baseline) | $0.419 \pm 0.007$ | $20.46 \pm 0.22$ | $21.15 \pm 0.23$ | $+0.69 \pm 0.44$ | $[+0.150, +1.230]$ |
| Exogenous Swap $+\mathcal{L}_{\text{X-exo}}$ | $0.359 \pm 0.019$ | $22.27 \pm 0.08$ | $19.09 \pm 0.10$ | $-3.18 \pm 0.13$ | $[-3.343, -3.008]$ |
| Low-Sensitivity Encoder $+f_{\text{dino}}(\cdot)$ | $0.315 \pm 0.014$ | $22.56 \pm 0.09$ | $19.20 \pm 0.08$ | $-3.36 \pm 0.08$ | $[-3.459, -3.262]$ |
| Robust Action Supervision $+\lambda\mathcal{L}_{\xi\text{-robust}}$ | **$0.120 \pm 0.004$** | **$22.76 \pm 0.11$** | **$18.81 \pm 0.05$** | **$-3.95 \pm 0.12$** | $[-4.094, -3.796]$ |

### Ablation Study
On the cheetah-run benchmark from the Distracting Control Suite (DCS) under dynamic color shifts and continuous camera pose jitter, downstream policy control performance (Normalized Return) was evaluated to verify the individual contributions of the theoretically derived remedies:

| Training Objective / Remedy | Normalized Policy Return ↑ | One-sided $p$-value vs $\mathcal{L}_{\mathrm{LAM}}$ | Description |
|---|---|---|---|
| Behavior Cloning Bound $\pi_{\mathrm{BC}}(a \mid o)$ | $0.18 \pm 0.12$ | — | Fully-supervised expert reference upper bound |
| Vanilla LAM $\mathcal{L}_{\mathrm{LAM}}$ | $0.05 \pm 0.04$ | — | Collapses due to heavy exogenous visual interference |
| Adaptive Encoder $+f(\cdot)$ (EMA update) | $0.15 \pm 0.06$ | $< 0.001$ | Suppresses visual sensitivity and noise energy bound |
| Exogenous-Swap Recon. $+\mathcal{L}_{\text{X-exo}}$ | $0.16 \pm 0.07$ | $< 0.001$ | Enforces extraction of shared CCA canonical directions |
| Action-Pred Supervision $+$ Action-pred | $0.15 \pm 0.11$ | $< 0.001$ | Directly bounds cross-environment latent variance |
| Optical Flow Supervision $+$ Flow-pred | **$0.18 \pm 0.10$** | $< 0.001$ | Matches fully-supervised behavior cloning upper bound |

### Key Findings
- **Confirmation of Future Leakage in Baseline LAM**: Vanilla $\mathcal{L}_{\mathrm{LAM}}$ produces a positive $\Delta\text{PSNR}$ of $+0.69$ dB on Bridge V2 (with the 95% confidence interval strictly above zero), empirically confirming that standard reconstruction incentivizes the forward model to use the latent action as a shortcut to copy future frames.
- **Remedies Resolutely Invert the Leakage Diagnostic**: Incorporating low-sensitivity DINOv2 features ($-3.36$ dB), exogenous-swap reconstruction ($-3.18$ dB), or robust action supervision ($-3.95$ dB) flips $\Delta\text{PSNR}$ to large negative values, confirming that latent actions shift focus from predicting future backgrounds to encoding physical transitions.
- **Self-Supervised Optical Flow Rivals Full Action Supervision**: Utilizing off-the-shelf unsupervised optical flow as an $\eta$-robust target achieves a normalized return of $0.18$ on DCS cheetah-run, fully matching the performance of a behavior-cloning policy trained with 100% ground-truth action labels.

## Highlights & Insights
- **Bridging Heuristic Tricks to Formal Theory**: Prior works relied on empirical heuristics (such as adding optical flow or multi-view reconstruction). This paper provides rigorous mathematical proofs showing that exogenous swapping computes Canonical Correlation Analysis (CCA), while target supervision bounds latent action mismatch via the triangle inequality.
- **Identifying Raw Pixels as an Error Amplifier**: Through the mathematical bound $\mathbb{E}[\|\varepsilon\|^2 \mid s'] \le \mathbb{P}[\xi' \neq \xi \mid s'] \delta_h(s')$, the analysis demonstrates that selecting vision backbones with low exogenous sensitivity is fundamentally necessary to suppress optimization noise energy.
- **Diagnostic Utility of the $\xi'$-Swap Metric**: The proposed cross-environment diagnostic protocol (pairing current observation $o$ with swapped future frame $\tilde{o}'$ into IDM) provides a generalizable, non-invasive benchmark probe to assess whether any arbitrary LAM suffers from future leakage.

## Limitations & Future Work
- **Reliance on Linear Analysis Framework**: While linear derivations accurately predict nonlinear trends across grid-world, DCS, and Bridge V2 benchmarks, bridging the theoretical gap between simplified linear dynamical systems and deep overparameterized networks warrants deeper formalization.
- **Requirement of Paired Multi-View Trajectories for Swapping**: The $\mathcal{L}_{\text{X-exo}}$ objective requires synchronized observations across differing exogenous backgrounds, which is challenging to obtain in entirely unconstrained single-view web video crawls.
- **Future Directions**: Developing unsupervised causal disentanglement algorithms to automatically separate endogenous and exogenous signals from unpaired in-the-wild web video streams, and integrating these techniques into large vision-language-action (VLA) foundation models.

## Related Work & Insights
- **vs Zhang et al. (What do latent action models actually learn?)**: Zhang et al. modeled exogenous noise as an additive residual within controlled Markov processes, concluding that high-variance noise is preferentially learned; this work extends the formulation to Ex-BMDPs, uncovering the directional future information leakage shortcut and unifying multiple auxiliary remedies.
- **vs MVP-LAM**: MVP-LAM empirically used cross-viewpoint reconstruction in multi-camera setups; this paper provides its foundational theory, demonstrating that cross-viewpoint swapping optimizes CCA to eliminate viewpoint-specific disturbances.
- **vs LAOM / LAOF**: While LAOM and LAOF heuristically introduced auxiliary action or optical flow losses, this paper establishes the formal $\eta$-robust target framework, proving an explicit upper bound on cross-exogenous latent action variance as a function of target error and robustness parameter $\eta$.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first unified theoretical framework under Ex-BMDPs explaining future leakage and proving CCA equivalence for latent action models.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive coverage spanning synthetic linear simulations, nonlinear grid-worlds, continuous robotic control (DCS), and real robot datasets (Bridge V2).
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivations, elegant structural alignment between theory and experiments, and lucid exposition.
- Value: ⭐⭐⭐⭐⭐ Provides profound foundational insights and practical diagnostic metrics for scalable robot learning and VLA pre-training from unannotated video.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Why Do DiT Editors Drift? Plug-and-Play Low Frequency Alignment in VAE Latent Space](../image_generation/why_do_dit_editors_drift_plug-and-play_low_frequency_alignment_in_vae_latent_spa.md)
- [\[NeurIPS 2026\] World Models as Group Actions](world_models_as_group_actions.md)
- [\[NeurIPS 2026\] Take It or Leave It: Intent-Controlled Partial Optimal Transport](https://en.papernotes.org/NeurIPS2026/optimization/take_it_or_leave_it_intent-controlled_partial_optimal_transport/)
- [\[NeurIPS 2026\] Negation Neglect: When Models Fail to Learn Negations in Training](../llm_nlp/negation_neglect_when_models_fail_to_learn_negations_in_training.md)
- [\[AAAI 2026\] How Hard is it to Explain Preferences Using Few Boolean Attributes?](../../AAAI2026/others/how_hard_is_it_to_explain_preferences_using_few_boolean_attributes.md)

</div>

<!-- RELATED:END -->

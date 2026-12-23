---
title: >-
  [Paper Note] Efficient Adjoint Matching for Fine-tuning Diffusion Models
distinctions: [Spotlight]
description: >-
  [NeurIPS2026][Image Generation][Diffusion Model Fine-tuning] Efficient Adjoint Matching (EAM) reformulates stochastic optimal control with a linear base drift and modified terminal cost, eliminating SDE simulation and backward adjoint integration for up to 4x faster reward fine-tuning.
tags:
  - NeurIPS2026
  - Image Generation
  - Diffusion Models
  - Stochastic Optimal Control
  - Reward Fine-tuning
date: 2026-10-25
content_hash: b78533ad52c5cb13
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/efficient_adjoint_matching_for_fine-tuning_diffusion_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/efficient_adjoint_matching_for_fine-tuning_diffusion_models/) for clean math rendering, diagrams, and cross-venue search.

# Efficient Adjoint Matching for Fine-tuning Diffusion Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.11480](https://arxiv.org/abs/2605.11480)  
**Code**: [https://github.com/swswss/EAM](https://github.com/swswss/EAM)  
**Area**: Image Generation  
**Keywords**: diffusion model fine-tuning, stochastic optimal control, adjoint matching, reward fine-tuning, linear base drift  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/efficient_adjoint_matching_for_fine-tuning_diffusion_models/](https://en.papernotes.org/NeurIPS2026/image_generation/efficient_adjoint_matching_for_fine-tuning_diffusion_models/)  

## TL;DR
EAM redesigns the reference drift and terminal cost to avoid full stochastic rollouts and backward adjoint simulation during training. It preserves the optimal controlled path measure in the idealized formulation and uses one-quarter of the standard AM baseline’s GPU hours in the reported comparisons.

## Background & Motivation
Diffusion and flow matching models have become the cornerstone of modern large-scale text-to-image synthesis. Despite their ability to produce photorealistic images under standard pretraining objectives, pretrained models often fall short in adhering to nuanced human preferences, aesthetic criteria, and complex text prompt instructions. To address this misalignment, reward-based fine-tuning has emerged as the standard post-training paradigm. Among various alignment strategies, reward-gradient-based approaches directly exploit the local gradient directions provided by differentiable preference models (such as PickScore, HPSv2, and ImageReward), demonstrating substantially higher sample efficiency compared to reward-value-based policy gradient methods that require sampling 12 to 24 rollouts per prompt.

Within this line of inquiry, Adjoint Matching (AM) established a principled theoretical formulation by casting reward fine-tuning into a stochastic optimal control (SOC) problem with distributional convergence guarantees. However, AM suffers from prohibitive computational overhead during training. Because AM adopts the non-trivial drift from the pretrained model as its base dynamics, the requirement of memorylessness forces training to simulate full generative trajectories using stochastic SDE solvers (typically requiring 40 function evaluations, or NFEs) and to store the entire trajectory in memory. Subsequently, it must simulate an adjoint ODE backward along the trajectory, which requires a product of the pretrained network's transposed input Jacobian and the adjoint vector at every integration step.

The core tension lies in the conventional coupling between the reference base dynamics and the pretrained model's generative drift, which renders both forward trajectory construction and backward adjoint propagation heavily reliant on multi-step neural network evaluations. This work breaks this coupling by observing that the reference base dynamics can be completely redesigned as long as the controlled terminal marginal and the optimal path measure remain unchanged. **Core idea: redesign the SOC base drift as a memoryless linear vector field and compensate it with a corrected terminal cost, which enables training-time trajectory construction via few-step deterministic ODE endpoint sampling followed by single-step noising, and yields a closed-form adjoint state that eliminates backward adjoint simulation entirely, achieving up to 4x training acceleration without altering the optimum.**

## Method

### Overall Architecture
Efficient Adjoint Matching (EAM) redesigns the reference process in stochastic optimal control; it does not replace the generative network with a linear model. At each update, EAM generates an endpoint $X_1$ with the current velocity field under stop-gradient, then obtains $X_t$ by endpoint-conditioned noising. The corrected terminal cost gradient combines the reward gradient at $X_1$ with a pretrained score estimate at $X_t$; closed-form adjoint scaling turns it into supervision for control regression. The diagram shows training data flow. Inference uses only the fine-tuned velocity field for sampling, without the reward, terminal cost, or adjoint computation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Gaussian noise"] --> B["Few-step ODE sampling<br/>Stop gradient, get X1"]
    B --> C["Endpoint-Conditioned Noising<br/>Sample Xt from original kernel"]
    B -->|Endpoint reward gradient| D["Corrected Terminal Cost<br/>Combine gradient terms"]
    C -->|Pretrained score estimate| D
    D --> E["Closed-Form Adjoint Scaling<br/>Multiply by time-dependent factor"]
    C -->|Control network input| F["Control regression<br/>Update velocity network LoRA"]
    E -->|Regression supervision| F
```

### Key Designs

**1. Endpoint-Conditioned Noising: Sampling Only the State Pair Needed by the Loss**

EAM keeps the diffusion coefficient $\sigma(t)=\sqrt{2(1-t)/t}$ and writes the base drift as $b(x,t)=D(t)x$. It imposes two conditions on the reference process: $X_0$ and $X_1$ must be independent (the paper's memorylessness condition), and the endpoint-conditioned noising kernel must remain $q_t(X_t|X_1)=\mathcal{N}(tX_1,(1-t)^2I)$. Proposition 3.1 gives the resulting drift family:

$$D(t)=\frac{2Ct^2-1}{t(2Ct^2-2t+1)},\qquad C>\frac{1}{2}.$$

At optimal control, the conditional distribution of $X_t$ given $X_1$ is exactly $q_t$ (Eq. 12). Algorithm 1 therefore samples the endpoint with a deterministic ODE using the current velocity field under stop-gradient (10 function evaluations in the main experiments). It then draws $t$ uniformly and sets $X_t=tX_1+(1-t)\epsilon$, with $\epsilon\sim\mathcal{N}(0,I)$. Training no longer needs to simulate or store a full stochastic trajectory. For a nonoptimal control, this only approximates the joint distribution of the state pair. The optimal control is a fixed point of the idealized regression, not a guarantee that practical iterations converge.

**2. Corrected Terminal Cost: Compensating for the Change in Reference Distribution**

The linear reference process ends at $\mathcal{N}(0,(2C-1)I)$. Keeping AM's reward-only cost would tilt this Gaussian, not the pretrained terminal distribution. Because the optimal terminal density is proportional to $p_1^{\text{base}}e^{-g}$, EAM adds the difference between the reference and pretrained terminal log densities to $-\beta r$. Under the idealization of an exact pretrained velocity field, Theorem 3.3 shows that the two SOC formulations share not only the reward-tilted terminal distribution but also the optimal controlled drift and path measure. Their optimal controls differ because they are defined relative to different reference processes.

In practice, the pretrained terminal score $\nabla\log p_1^{\text{pt}}(X_1)$ in the exact cost gradient is not directly available. EAM applies Tweedie's formula to the already sampled $(X_t,t)$ and combines the score estimate with the Gaussian reference term and the reward gradient at $X_1$ (Eq. 21):

$$\widehat{\nabla g}=-\frac{X_1}{2C-1}+\frac{X_t-t v^{\text{pt}}(X_t,t)}{1-t}-\beta\nabla r(X_1).$$

This avoids extra noising and deliberately evaluating the velocity near $t\approx1$, where $1/(1-t)$ amplifies errors. The trade-off is bias when $t$ is far from 1. The theoretical terminal cost is exact; its practical gradient estimate is not.

**3. Closed-Form Adjoint Scaling: No Backward Integration Along the Trajectory**

AM's base drift contains the pretrained velocity network, so every backward integration step needs a product of the transposed Jacobian and the adjoint vector. EAM's base drift has Jacobian $D(t)I$, reducing the adjoint ODE to a linear equation with the same coefficient for every coordinate. Equation 47 gives the scaling $a(t;X_t)=\Phi_t\nabla g(X_1)$, where $\Phi_t=(2C-1)t/(2Ct^2-2t+1)$. For a given exact terminal gradient, this mapping is exact and does not access $X_t$ along the trajectory. The practical target substitutes the gradient estimate above, which still uses $X_t$. This removes back-propagation along the adjoint path, not computation of the reward gradient or back-propagation of the training loss.

### Loss & Training
The fine-tuned velocity field $v^{\text{ft}}$ parameterizes the control as $u(x,t)=(-D(t)x-x/t+2v^{\text{ft}}(x,t))/\sigma(t)$. Substituting it into the controlled drift $b+\sigma u$ cancels the reference drift. Initializing the LoRA model with the pretrained velocity therefore recovers the pretrained generative SDE. On the sampled state pairs, regression with the estimated terminal cost gradient, before implementation weighting, is:

$$\mathcal{L}_{\text{EAM}}=\mathbb{E}\left[\frac{1}{2}\left\|u(X_t,t)+\sigma(t)\Phi_t\widehat{\nabla g}\right\|^2\right].$$

Gradients update LoRA through the trainable control at this step, not through the endpoint sampler. Practical training uses $w(t)=(1-t)^{0.9}/t^{1.5}$ to scale the reward term and $1/w(t)$ to weight the loss, with $C=0.51$ by default.

## Key Experimental Results

### Main Results
The experiments are conducted on 4 NVIDIA A100 GPUs fine-tuning Stable Diffusion 3.5-Medium (SD3.5-M) with rank-32 LoRA on Pick-a-Pic prompts, evaluated on DrawBench with 10-step DPM-Solver++. The main quantitative results across human preference and text alignment metrics are summarized below:

| Method | Reward Objective | PickScore ↑ | CLIPScore ↑ | ImageReward ↑ | HPSv2.1 ↑ | Aesthetics ↑ |
|---|---|---|---|---|---|---|
| SD3.5-M (Pretrained) | None | 20.34 | 0.226 | -0.58 | 0.214 | 5.29 |
| SD3.5-M + CFG | Inference Guidance | 21.82 | **0.275** | 0.65 | 0.265 | 5.41 |
| AM (Adjoint Matching) | PickScore | 23.00 | 0.259 | **0.97** | 0.292 | 6.25 |
| **EAM (Ours)** | PickScore | **23.16** | 0.252 | 0.95 | **0.297** | **6.27** |
| AM (Adjoint Matching) | Pick + HPS + Aesthetic | 23.06 | 0.253 | 0.83 | 0.303 | 6.21 |
| **EAM (Ours)** | Pick + HPS + Aesthetic | 22.93 | **0.261** | **0.98** | **0.306** | **6.56** |

### Ablation Study
To quantify the source of EAM's computational and memory efficiency, the table below provides a detailed breakdown of the trajectory and adjoint phases under matched-NFE and isolated iteration costs:

| Configuration / Phase | Sampling & NFE | Training Time (GPU hrs) ↓ | Per-Iter Time (s) ↓ | Peak Memory (GB) ↓ | PickScore ↑ |
|---|---|---|---|---|---|
| AM Baseline | SDE, 40 NFE | 64 | - | - | 23.00 |
| AM Low-step Attempt | SDE, 10 NFE | 80 | - | - | 23.03 |
| **EAM (Ours)** | **ODE, 10 NFE** | **16** | - | - | **23.16** |
| Trajectory Phase (AM) | SDE trajectory simulation | - | 16.7 | 27.4 | - |
| Trajectory Phase (EAM) | ODE endpoint sampling | - | **4.5** (-73%) | **27.2** | - |
| Adjoint Phase (AM) | ODE backward with JVP | - | 34.7 | 73.6 | - |
| Adjoint Phase (EAM) | Closed-form evaluation | - | **0.4** (-99%) | **1.6** (-98%) | - |

On SD3.5-M, $C=0.501,0.51,1.0$ yield PickScores of 22.53, 23.16, and 21.97, respectively (Table 4). Smaller $C$ places more weight on the difference between the endpoint and the noise; the authors note that excessively large $C$ lets the extra noise term dominate. A separate ablation on SANA 1.0 keeps only the reward gradient and lowers PickScore from 23.30 to 21.68 (Table 8a). This is consistent with the theory: removing the correction changes the target distribution.

### Key Findings
- **One-quarter of the baseline AM training cost, with comparable or better scores on most metrics**: Training drops from 64 to 16 GPU hours on SD3.5-M, 36 to 9 on SANA 1.0, and 120 to 30 on SANA 1.5 (Tables 3a and 6). Not every metric improves: on SD3.5-M, EAM scores slightly lower on CLIPScore and ImageReward in the single-reward setting and on PickScore in the multi-reward setting. The two methods' multi-reward weights and scales were tuned separately (Appendix B).
- **The adjoint phase accounts for most of the savings**: Its per-iteration time falls from 34.7 to 0.4 seconds, and peak memory from 73.6 to 1.6 GB. Table 3b covers only the trajectory and adjoint phases, excluding shared costs such as computing the reward gradient and back-propagating the loss.
- **Qualitative examples suggest better detail preservation**: The authors attribute this to retaining the original noising kernel and using 10-NFE ODE endpoint generation in both training and evaluation. This does not mean that the intermediate states constructed during training lie on the inference ODE trajectory.

## Highlights & Insights
- **Decoupling the Reference Process from Pretrained Models**: A profound insight of this work is recognizing that SOC reward fine-tuning does not necessitate using the complex pretrained velocity as the reference base drift. Shifting to an analytical linear drift converts expensive neural network differential operations into closed-form scalar scalings.
- **Same theoretical optimum, different training objectives**: The optimal controlled path measures coincide under an exact pretrained velocity field and terminal cost, but the reference drifts, relative controls, and optimization objectives differ. The practical implementation estimates the terminal score, so the theorem does not establish equivalent training trajectories or final models.
- **Consistent Endpoint Sampling in Training and Inference**: Using the same few-step ODE sampling scheme reduces mismatch in the endpoint distributions. Training intermediate states are still constructed separately with the noising kernel.

## Limitations & Future Work
- **Fixed-Point Iteration Heuristic**: Intermediate state sampling from the endpoint perturbation kernel is exact only at the optimal control. Although optimal control is a fixed point of EAM, optimization dynamics under finite model capacity could encounter slight practical drift.
- **The admissible range is not an empirical recommendation**: The linear drift family requires $C>0.5$. The experiments default to $0.51$, not a universal optimum. In Table 4, both $C=0.501$ and $C=1.0$ yield lower PickScore than $C=0.51$.
- **Exploration of Advanced RL Optimization Techniques**: Future directions include incorporating experience replay buffers, mixed off-policy trajectory rollouts, and adaptive hyperparameter scheduling to further stabilize fine-tuning.

## Related Work & Insights
- **vs Adjoint Matching (AM)**: AM computes adjoints backward along stochastic trajectories; EAM constructs state pairs from ODE endpoints and conditional noising. At 10 training-sampling NFEs on SD3.5-M, AM used 80 GPU hours and EAM used 16. The reported fourfold difference uses the 40-NFE, 64-GPU-hour AM baseline.
- **Reward values versus reward gradients**: Section 5 cites reward-value methods that generate 12–24 images per prompt. EAM uses one endpoint’s reward gradient per state pair but requires a differentiable reward. Sample counts are not an end-to-end cost comparison at matched quality.
- **vs Adjoint Sampling**: Adjoint Sampling focuses on sampling from Boltzmann distributions starting from a Dirac prior with zero base drift. In contrast, EAM addresses continuous diffusion fine-tuning from Gaussian priors by discovering a non-trivial linear drift family matching the forward perturbation kernel.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ An exceptionally elegant reformulation that eliminates both simulation bottlenecks of AM via linear base drift and terminal cost correction.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive cross-architecture validation on SD3.5-M, SANA 1.0, and SANA 1.5 with granular timing and memory profile breakdowns.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivation and clear progression from motivation and structural conditions to theoretical proofs.
- Value: ⭐⭐⭐⭐⭐ Significantly lowers the computational barrier of reward-gradient diffusion alignment, making SOC fine-tuning practical for large models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Improved Techniques for Fine-Tuning Flow Models via Adjoint Matching: A Deterministic Framework](https://en.papernotes.org/NeurIPS2026/image_generation/improved_techniques_for_fine_tuning_flow_models_via_adjoint_matching_a_determini/)
- [\[AAAI 2026\] DogFit: Domain-guided Fine-tuning for Efficient Transfer Learning of Diffusion Models](../../AAAI2026/image_generation/dogfit_domain-guided_fine-tuning_for_efficient_transfer_learning_of_diffusion_mo.md)
- [\[NeurIPS 2026\] Revisiting Diffusion Fine-Tuning for Unsupervised Domain Adaptation](https://en.papernotes.org/NeurIPS2026/image_generation/revisiting_diffusion_fine-tuning_for_unsupervised_domain_adaptation/)
- [\[ICML 2025\] Zero-Shot Adaptation of Parameter-Efficient Fine-Tuning in Diffusion Models](../../ICML2025/image_generation/zero-shot_adaptation_of_parameter-efficient_fine-tuning_in_diffusion_models.md)
- [\[NeurIPS 2026\] Efficient bias mitigation in T2I diffusion models using Concept Graphs](https://en.papernotes.org/NeurIPS2026/image_generation/efficient_bias_mitigation_in_t2i_diffusion_models_using_concept_graphs/)

</div>

<!-- RELATED:END -->

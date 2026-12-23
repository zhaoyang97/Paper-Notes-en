---
title: >-
  [Paper Note] Diffusion Models without Classifier-free Guidance
description: >-
  [NeurIPS 2026][image_generation][Diffusion Models] Model-guidance (MG) replaces Classifier-free Guidance with end-to-end posterior score training, halving inference time and reaching 1.34 FID on ImageNet 256x256.
tags:
  - NeurIPS 2026
  - image_generation
  - Diffusion Models
  - Classifier-free Guidance
  - Model-guidance
date: 2026-10-26
content_hash: 57864814fb51fbf0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/diffusion_models_without_classifier-free_guidance/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/diffusion_models_without_classifier-free_guidance/) for clean math rendering, diagrams, and cross-venue search.

# Diffusion Models without Classifier-free Guidance

**Conference**: NeurIPS 2026  
**arXiv**: [2502.12154](https://arxiv.org/abs/2502.12154)  
**Code**: [https://github.com/tzco/Diffusion-wo-CFG](https://github.com/tzco/Diffusion-wo-CFG)  
**Area**: Image Generation  
**Keywords**: Diffusion Models, Classifier-free Guidance, Model Guidance, Inference Acceleration, Flow Matching  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/diffusion_models_without_classifier-free_guidance/](https://en.papernotes.org/NeurIPS2026/image_generation/diffusion_models_without_classifier-free_guidance/)  

## TL;DR
Presents Model-guidance (MG), an innovative training objective that internalizes implicit Bayesian posterior conditioning into a single-pass network, completely eliminating Classifier-free Guidance (CFG) at inference, doubling generation throughput, and achieving a state-of-the-art 1.34 FID on ImageNet 256×256.

## Background & Motivation
Diffusion models and flow matching frameworks have emerged as the foundational pillars of visual generative modeling, but they fundamentally struggle with the "low-temperature" sampling dilemma and insufficient conditioning alignment during vanilla sampling. To enhance image fidelity and strictly align generation with target prompts or class conditions, Classifier-free Guidance (CFG) has become a ubiquitous standard across almost all modern diffusion pipelines. In typical workflows, diffusion models randomly drop conditional labels during training by substituting an artificial empty label ($\varnothing$), and then at every reverse denoising step during inference, evaluate both conditional prediction $\epsilon_\theta(x_t, t, c)$ and unconditional prediction $\epsilon_\theta(x_t, t, \varnothing)$ to form an extrapolated trajectory.

Despite its ubiquity, standard CFG incurs steep structural and computational penalties. In terms of efficiency, evaluating two separate forward passes per step doubles the number of function evaluations (NFEs), severely bottlenecking real-time inference latency and doubling compute budgets. Mechanistically, compelling a single network to perform multitask learning across conditional and unconditional distributions dilutes representational capacity and induces undesirable biases toward empty-token pseudo-distributions. More critically, CFG's artificial vector extrapolation does not correspond to the true score function of any valid heat diffusion process; greedily pushing samples toward areas of high posterior likelihood severely distorts sampling trajectories, causing mode dropping, color over-saturation, and structural oversimplification.

To resolve these long-standing contradictions, this paper eliminates inference-time dual-pass extrapolation by pre-incorporating the guidance mechanism directly into the training objective. Because a conditional diffusion model naturally captures information about the posterior distribution of conditions via Bayes' rule, the model itself can serve as an implicit classifier to supervise the calibrated posterior score. **Core idea: propose Model-guidance (MG), an end-to-end training framework that leverages the model's own EMA predictions to online estimate the condition posterior score and calibrate the training target, eliminating CFG at inference, doubling sampling throughput, and speeding up training convergence by over 6.5× with superior image quality.**

## Method

### Overall Architecture
Model-guidance (MG) formulates a unified training objective for diffusion and flow matching models such that the converged network directly generates high-fidelity, condition-aligned samples through standard single-pass ODE/SDE solvers without any unconditional evaluation or post-hoc guidance extrapolation. The end-to-end pipeline takes noisy latents $x_t$ and conditions $c$, leverages the network's own EMA shadow weights to compute online score differences between conditional and unconditional outputs as posterior gradient estimates, and uses a stop-gradient operator to form the calibrated supervision target.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input data (x_0, c) and Gaussian noise ε<br/>Forward perturbation to construct noisy latent x_t"] --> B["Implicit Bayesian Posterior & Single-Branch Objective<br/>Estimate ∇log p(c|x_t) using model outputs"]
    B --> C["Stop-Gradient & EMA Shadow Network Updating<br/>sg(ε̃_θ(x_t,t,c) - ε̃_θ(x_t,t,∅)) provides stable targets"]
    C --> D["Construct Calibrated Target & Single-Pass Optimization<br/>L_MG = ||ε_θ(x_t,t,c) - ε'||²"]
    D --> E["Adaptive Guidance Scheduling & Scale-Aware Injection<br/>Dynamic w update or scalar condition injection"]
    E --> F["Inference Sampling: Single-Forward Unconstrained Generation<br/>Discard unconditional forward, 2× inference speedup"]
```

During training, for any noisy state $x_t$, MG constructs the calibrated target $\epsilon'$ (for diffusion) or $u'$ (for flow models) to update model parameters via mean squared error. At inference time, the model executes ordinary single-pass integration where every denoising step requires only one forward evaluation, halving generation latency.

### Key Designs

**1. Implicit Bayesian Posterior & Single-Branch Objective: Internalizing CFG into the Training Loss**

Standard conditional diffusion models maximize the conditional log-likelihood $\nabla_{x_t} \log p_\theta(x_t|c)$, which tends to overlook conditioning signals, while classifier-guided methods modify the joint distribution to $\tilde{p}_\theta(x_t|c) \propto p_\theta(x_t|c) p_\theta(c|x_t)^w$. The foundational insight of this work is to directly derive the score of this joint distribution:
$$\nabla_{x_t}\log\tilde{p}_\theta(x_t|c) = \nabla_{x_t}\log p_\theta(x_t|c) + w \cdot \nabla_{x_t}\log p_\theta(c|x_t)$$
Because explicit classifiers for noisy latents $x_t$ are unavailable, Bayes' rule expands the posterior log-likelihood into $\log p_\theta(c|x_t) = \log p_\theta(x_t|c) - \log p_\theta(x_t) + \log p(c) \propto \log p_\theta(x_t|c) - \log p_\theta(x_t)$. Since diffusion models approximate scores via $\nabla_{x_t}\log p_t(x_t|c) = -\frac{1}{\sigma_t}\epsilon_\theta(x_t, t, c)$ and $\nabla_{x_t}\log p_t(x_t) = -\frac{1}{\sigma_t}\epsilon_\theta(x_t, t, \varnothing)$, the posterior gradient is proportional to the difference between unconditional and conditional predictions:
$$\nabla_{x_t}\log p_\theta(c|x_t) \propto \frac{1}{\sigma_t}\left(\epsilon_\theta(x_t, t, \varnothing) - \epsilon_\theta(x_t, t, c)\right)$$
Instead of computing both branches at inference time, MG modifies the training regression target directly:
$$\epsilon' = \epsilon + w \cdot (\tilde{\epsilon}_\theta(x_t, t, c) - \tilde{\epsilon}_\theta(x_t, t, \varnothing))$$
By training the conditional network to predict $\epsilon'$ in one forward pass, the model natively tracks calibrated posterior trajectories at inference time without requiring any dual-branch evaluation.

**2. Stop-Gradient & EMA Shadow Network Updating: Preventing Self-Reinforcing Collapse**

Because the revised target $\epsilon'$ depends on model predictions, calculating gradients through both the online predictor and the target would create an unstable recursive feedback loop, triggering severe optimization divergence or representational collapse. Drawing inspiration from self-supervised learning principles (e.g., BYOL), the objective explicitly applies a stop-gradient operator $\text{sg}(\cdot)$. Furthermore, the differential correction is evaluated using the Exponential Moving Average (EMA) shadow model $\tilde{\epsilon}_\theta$:
$$\epsilon' = \epsilon + w \cdot \text{sg}\left(\tilde{\epsilon}_\theta(x_t, t, c) - \tilde{\epsilon}_\theta(x_t, t, \varnothing)\right)$$
This operator blocks backpropagation into the target branch. The slowly evolving EMA shadow network serves as a smooth implicit teacher that mitigates high-frequency batch noise and guarantees numerical training stability.

**3. Adaptive Guidance Scheduling & Scale-Aware Injection: Automated Balancing and Flexible Control**

In fixed-weight setups, the hyperparameter $w$ dictates the trade-off between sample fidelity and diversity. Conducting extensive grid searches during large-scale pretraining is computationally prohibitive. To address this, the authors introduce two complementary solutions. First, an **adaptive dynamic schedule** starts with $w=0$ (vanilla diffusion) and incrementally updates $w$ via EMA tracking based on validation metrics, raising $w$ when quality plateaus and stabilizing at the Pareto frontier upon convergence. Second, **scale-aware network conditioning** takes the scalar scale $w$ as an explicit condition embedded into the DiT blocks alongside timestep $t$:
$$\mathcal{L}_{\text{MG}} = \mathbb{E}_{t, (x_0, c), \epsilon, w} \|\epsilon_\theta(x_t, t, c, w) - (\epsilon + w \cdot \text{sg}(\epsilon_\theta(x_t, t, c, 1) - \epsilon_\theta(x_t, t, \varnothing, 0)))\|^2$$
This formulation allows a single model checkpoint to dynamically traverse the fidelity-diversity curve at inference time while strictly maintaining single-forward execution for any $w$.

**4. Law of Total Probability for Unconditional Score: Eliminating Empty-Class Interference**

In standard CFG and default MG formulations, estimating the marginal score $\nabla_{x_t}\log p_t(x_t)$ relies on randomly dropping conditioning labels to an empty class $\varnothing$. To eradicate multitask interference caused by artificial empty labels, the authors leverage the law of total probability:
$$\nabla_{x_t}\log p_t(x_t) = \nabla_{x_t}\log \sum_c p_t(x_t|c)p(c) \approx -\frac{1}{N\sigma_t}\sum_{i=1}^N \epsilon_\theta(x_t, t, c_i)$$
By averaging predictions across $N$ sampled classes within a batch, the model forms an unbiased estimate of the unconditional score. This enables training without ever introducing an empty token, dedicating $100\%$ of model capacity to genuine conditional distributions.

### A Worked Example
Consider a single training iteration on ImageNet:
1. **Batch Sampling**: Draw clean image latents $x_0 \in \mathbb{R}^{32 \times 32 \times 4}$ with class label $c$, sample standard Gaussian noise $\epsilon \sim \mathcal{N}(0, I)$, and uniform timestep $t \sim \mathcal{U}(0, 1)$.
2. **Perturbation**: Compute the noisy latent $x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon$.
3. **Target Calibration via Shadow Network**: Run the EMA shadow model to evaluate $\tilde{\epsilon}_\theta(x_t, t, c)$ and $\tilde{\epsilon}_\theta(x_t, t, \varnothing)$ (or marginal class averages). With guidance scale $w=1.5$, construct the target:
   $$\epsilon' = \epsilon + 1.5 \cdot \text{sg}\left(\tilde{\epsilon}_\theta(x_t, t, c) - \tilde{\epsilon}_\theta(x_t, t, \varnothing)\right)$$
4. **Loss Computation & Backprop**: Feed $x_t$ and condition $c$ into the online model to produce $\epsilon_\theta(x_t, t, c)$, compute MSE loss $\mathcal{L}_{\text{MG}} = \|\epsilon_\theta(x_t, t, c) - \epsilon'\|^2$, and perform a standard backward pass through the online network with AdamW.
5. **Inference Evaluation**: During inference, starting from pure Gaussian noise, each ODE integration step invokes $\epsilon_\theta(x_t, t, c)$ exactly once, yielding state-of-the-art visual samples in 50 or 250 steps with half the NFE of CFG.

### Loss & Training
The Model-guidance objective applies seamlessly to both diffusion models and flow matching frameworks:
- **Diffusion Objective**:
  $$\mathcal{L}_{\text{MG-Diffusion}} = \mathbb{E}_{t, (x_0, c), \epsilon} \left\| \epsilon_\theta(x_t, t, c) - \left( \epsilon + w \cdot \text{sg}(\tilde{\epsilon}_\theta(x_t, t, c) - \tilde{\epsilon}_\theta(x_t, t, \varnothing)) \right) \right\|^2$$
- **Flow Matching Objective**:
  $$\mathcal{L}_{\text{MG-Flow}} = \mathbb{E}_{t, (x_0, c), \epsilon} \left\| u_\theta(x_t, t, c) - \left( u + w \cdot \text{sg}(u_\theta(x_t, t, c) - u_\theta(x_t, t, \varnothing)) \right) \right\|^2$$
where the ground-truth velocity is $u = x_0 - \epsilon$. Optimization employs AdamW (learning rate $1\times 10^{-4}$, weight decay 0) with batch size 256. Condition drop ratio $\lambda$ defaults to 0.10, and EMA momentum is set to 0.9999. Integrating MG into existing diffusion codebases requires modifying only a single line of loss computation.

## Key Experimental Results

### Main Results
On ImageNet $256 \times 256$ conditional image generation (evaluated with 50K samples), the method was benchmarked against leading diffusion and autoregressive baselines:

**Table 1: ImageNet 256×256 Performance Without CFG**

| Model | FID $\downarrow$ | sFID $\downarrow$ | IS $\uparrow$ | Precision $\uparrow$ | Recall $\uparrow$ | Throughput (img/s) $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ADM | 10.9 | - | 101.0 | 0.69 | 0.63 | - |
| VDM++ | 2.40 | - | 225.3 | 0.78 | 0.66 | - |
| LDM-4 | 10.5 | - | 103.5 | 0.71 | 0.62 | - |
| U-ViT-H | 8.97 | - | 136.7 | 0.69 | 0.63 | - |
| MDTv2 | 5.06 | - | 155.6 | 0.72 | 0.66 | 0.20 |
| REPA | 5.90 | 6.33 | 162.1 | 0.71 | 0.56 | 0.76 |
| L-DiT | 2.17 | 4.36 | 205.6 | 0.77 | 0.65 | 0.06 |
| VAR-d30 | 2.16 | - | 288.7 | 0.81 | 0.61 | 11.2 |
| RAR-XXL | 3.83 | - | 274.5 | 0.79 | 0.61 | 3.90 |
| MAR-H | 2.35 | - | 227.8 | 0.79 | 0.62 | 0.60 |
| **DiT-XL/2 (Baseline)** | 9.62 | 6.85 | 121.5 | 0.67 | 0.67 | 0.20 |
| **DiT-XL/2 + MG (Ours)** | **2.03** | **4.36** | **292.1** | **0.81** | **0.66** | **0.20** |
| *Relative Improvement* | *+78.9%* | *+36.4%* | *+140%* | *+20.9%* | *-1.49%* | *0.0%* |
| **SiT-XL/2 (Baseline)** | 8.61 | 6.32 | 131.7 | 0.68 | 0.67 | 0.76 |
| **SiT-XL/2 + MG (Ours)** | **1.34** | **4.58** | **321.5** | **0.81** | **0.65** | **0.76** |
| *Relative Improvement* | *+84.4%* | *+27.5%* | *+144%* | *+19.1%* | *-2.99%* | *0.0%* |

**Table 2: ImageNet 256×256 Comparison Against Models Using CFG**

| Model | Uses CFG | FID $\downarrow$ | sFID $\downarrow$ | IS $\uparrow$ | Precision $\uparrow$ | Recall $\uparrow$ | Throughput (img/s) $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ADM | Yes | 4.59 | 5.25 | 186.7 | 0.82 | 0.52 | - |
| VDM++ | Yes | 2.12 | - | 267.7 | 0.81 | 0.65 | - |
| LDM | Yes | 3.60 | - | 247.7 | 0.87 | 0.48 | - |
| U-ViT-H | Yes | 2.29 | 5.68 | 263.9 | 0.82 | 0.57 | - |
| MDTv2 | Yes | 1.58 | 4.52 | 314.7 | 0.79 | 0.65 | 0.10 |
| REPA | Yes | 1.42 | 4.70 | 305.7 | 0.80 | 0.65 | 0.39 |
| L-DiT | Yes | 1.35 | 4.15 | 295.3 | 0.79 | 0.65 | 0.03 |
| DiT-XL/2 | Yes | 2.27 | 4.60 | 278.2 | 0.83 | 0.57 | 0.10 |
| **DiT-XL/2 + MG (Ours)** | **No** | **2.03** | **4.36** | **292.1** | **0.81** | **0.66** | **0.20 (+100%)** |
| SiT-XL/2 | Yes | 2.06 | 4.49 | 277.5 | 0.83 | 0.59 | 0.39 |
| **SiT-XL/2 + MG (Ours)** | **No** | **1.34** | **4.58** | **321.5** | **0.81** | **0.65** | **0.76 (+94.9%)** |

### Ablation Study
Ablations on DiT-B/2 and SiT-B/2 (trained for 400K iterations) explore the impact of the guidance weight parameter $w$:

**Table 3: Ablation on Guidance Scale $w$ (DiT-B/2 and SiT-B/2)**

| Architecture | Guidance Scale $w$ | FID $\downarrow$ | sFID $\downarrow$ | IS $\uparrow$ | Precision $\uparrow$ | Recall $\uparrow$ | Description |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| DiT-B/2 | 1.00 (Vanilla) | 43.5 | 36.7 | 39.23 | 0.62 | 0.34 | Baseline unguided setup |
| + MG | 1.25 | 9.86 | 8.87 | 176.1 | 0.81 | 0.37 | Dramatic quality improvement |
| + MG | 1.50 | **7.24** | **5.56** | 189.2 | 0.84 | 0.38 | Optimal manual configuration |
| + MG | 1.75 | 8.21 | 6.63 | 197.2 | 0.86 | 0.38 | Enhanced fidelity |
| + MG | 2.00 | 9.66 | 7.90 | 224.7 | 0.85 | 0.39 | Slight diversity tradeoff |
| + MG | Auto (Dynamic) | 7.60 | 6.29 | 192.4 | 0.85 | 0.38 | Tuning-free, matches optimum |
| SiT-B/2 | 1.00 (Vanilla) | 33.0 | 27.8 | 65.24 | 0.68 | 0.35 | Flow matching baseline |
| + MG | 1.25 | 8.94 | 7.87 | 194.3 | 0.83 | 0.38 | Drastic jump in fidelity |
| + MG | 1.50 | **6.49** | **5.69** | 212.3 | 0.86 | 0.38 | Optimal manual configuration |
| + MG | 1.75 | 8.03 | 6.91 | 221.0 | 0.86 | 0.39 | Elevated Inception Score |
| + MG | 2.00 | 9.14 | 7.99 | 236.7 | 0.88 | 0.40 | High precision bias |
| + MG | Auto (Dynamic) | 6.86 | 5.88 | 219.1 | 0.87 | 0.38 | Strong tuning-free performance |

### Key Findings
- **Quality and Throughput Breakthrough**: Without CFG, MG reduces FID by 78.9% on DiT-XL/2 and 84.4% on SiT-XL/2. In absolute terms, SiT-XL/2 + MG establishes a new state-of-the-art FID of 1.34, outperforming models that rely on CFG while running at roughly double the inference throughput (from 0.39 to 0.76 img/s).
- **Accelerated Convergence**: As shown in Figure 5 of the paper, MG converges $\ge 6.5\times$ faster than vanilla diffusion models to target FID thresholds, achieving approximately 60% better performance across identical training iteration counts.
- **Preserved Distribution Coverage**: Traditional CFG forces samples into over-concentrated modes, degrading Recall (e.g., DiT-XL/2 with CFG has a Recall of 0.57); in contrast, MG maintains a high Recall of 0.65–0.66 while achieving 0.81 Precision, completely avoiding mode collapse and unnatural over-saturation.
- **Consistent Scaling**: Across B/2, L/2, and XL/2 model sizes and high-resolution ImageNet $512 \times 512$ datasets (SiT-XL/2 + MG achieves 2.24 FID), MG consistently yields robust, scalable gains.

## Highlights & Insights
- **Inference Heuristics Transformed into Training Supervision**: Rather than treating CFG as a post-hoc sampling extrapolation trick, the authors recognize that posterior gradients can be learned online during pretraining, achieving single-forward inference without quality loss.
- **Extreme Elegance and Modularity**: The core training formulation requires modifying only one line of code in standard diffusion training pipelines, making it a zero-friction, drop-in replacement for existing frameworks.
- **Single-Stage Paradigm vs. Multi-Stage Distillation**: Unlike complex offline teacher-student distillation pipelines (such as Rectified Flow distillation or Guided Distillation), MG trains from scratch in an end-to-end single stage, drastically reducing infrastructure and storage requirements.

## Limitations & Future Work
- **Slight Training-Time Overhead**: Although inference is accelerated by $2\times$, evaluating the EMA shadow model's conditional and unconditional outputs during training adds a minor computational cost to each training step (without backward graph allocation).
- **Validation on Open-Domain Multimodal Prompts**: While validated rigorously on class-conditional ImageNet, adapting the method to open-domain text-to-image foundation models with complex prompt conditioning warrants further exploration.
- **Future Directions**: Combining Model-guidance with multi-step consistency models or zero-empty-token total probability estimation to establish native CFG-free foundation models for multi-modal generation.

## Related Work & Insights
- **vs Classifier-Free Guidance (CFG)**: CFG requires two network passes per reverse step at inference, distorting trajectories and pruning diversity; MG derives the implicit posterior score directly in training, achieving halved latency with improved diversity and fidelity.
- **vs Distillation-based Methods (e.g., Guided Distillation, Rectified Flow)**: Distillation requires training a separate teacher model first and running offline data generation; MG achieves end-to-end single-stage training directly from raw data.
- **vs LightningDiT & REPA**: LightningDiT compresses patch sizes to $1\times 1$ causing a $16\times$ surge in self-attention compute, while REPA relies on external pretrained vision backbones; MG requires only $\approx 12\%$ of sampling compute while beating both with a state-of-the-art 1.34 FID on SiT-XL/2.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates an innovative paradigm that internalizes Bayesian posterior score correction into single-pass diffusion training.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarks across DiT/SiT variants, ImageNet 256/512, throughput benchmarks, and ablation studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Elegant mathematical derivations, rigorous conceptual argumentation, and lucid presentation.
- Value: ⭐⭐⭐⭐⭐ Outstanding academic insight coupled with exceptional practical utility, poised to reshape future diffusion pretraining.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Opening the Black Box of Classifier-free Guidance via Information Bottleneck](https://en.papernotes.org/NeurIPS2026/image_generation/opening_the_black_box_of_classifier-free_guidance_via_information_bottleneck/)
- [\[ICLR 2026\] Overshoot and Shrinkage in Classifier-Free Guidance: From Theory to Practice](../../ICLR2026/image_generation/overshoot_and_shrinkage_in_classifier-free_guidance_from_theory_to_practice.md)
- [\[AAAI 2026\] Studying Classifier(-Free) Guidance From A Classifier-Centric Perspective](../../AAAI2026/image_generation/studying_classifier-free_guidance_from_a_classifier-centric_perspective.md)
- [\[ICLR 2026\] Stage-wise Dynamics of Classifier-Free Guidance in Diffusion Models](../../ICLR2026/image_generation/stage-wise_dynamics_of_classifier-free_guidance_in_diffusion_models.md)
- [\[CVPR 2026\] C$^2$FG: Control Classifier-Free Guidance via Score Discrepancy Analysis](../../CVPR2026/image_generation/c2fg_control_classifier-free_guidance_via_score_discrepancy_analysis.md)

</div>

<!-- RELATED:END -->

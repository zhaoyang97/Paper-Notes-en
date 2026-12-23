---
title: >-
  [Paper Note] LEGATO: Good Identity Unlearning Is Continuous
description: >-
  [AAAI 2027][Interpretability][Machine Unlearning] LEGATO uses continuous adapters and trajectory regularization to reduce target identity similarity while preserving other outputs.
tags:
  - AAAI 2027
  - Interpretability
  - Machine Unlearning
  - Identity Privacy
  - Neural ODE
content_hash: ce7102f121b5324a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_safety/legato_good_identity_unlearning_is_continuous/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_safety/legato_good_identity_unlearning_is_continuous/) for clean math rendering, diagrams, and cross-venue search.

# LEGATO: Good Identity Unlearning Is Continuous

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2601.04282](https://arxiv.org/abs/2601.04282)  
**Code**: [https://github.com/sh-qiangchen/LEGATO](https://github.com/sh-qiangchen/LEGATO)  
**Area**: Safety  
**Keywords**: machine unlearning, identity privacy, neural ordinary differential equations, trajectory consistency  
**Web**: [https://en.papernotes.org/AAAI2027/llm_safety/legato_good_identity_unlearning_is_continuous/](https://en.papernotes.org/AAAI2027/llm_safety/legato_good_identity_unlearning_is_continuous/)  

## TL;DR

LEGATO freezes an image generator, uses an adjustable continuous feature transformation to reduce output similarity for a specified identity, and regularizes the trajectory to limit effects on other outputs.

## Background & Motivation

If a single reference image authorized for unlearning can specify the identity to protect, updating the model need not depend on a fully annotated training set. But the goal is not merely to change how the model reconstructs that image. Different photos can depict the same identity, while images of other people should change as little as possible. GUIDE uses one image to specify the identity and steers the output toward another target, but fine-tuning the entire generator is expensive and offers no explicit control over the strength of the feature transformation.

Forgetting and retention cannot be assessed with the same test. Low before-and-after similarity on the reference image does not show that other photos of the same identity are protected. A seemingly unchanged distribution of non-target images does not show that the target identity is suppressed. Even a loss function that measures both forgetting and retention at the output does not directly constrain the intermediate feature updates. **Core Idea: model unlearning as an adjustable trajectory inside a frozen generator, and discourage abrupt changes in the update direction along that trajectory.**

## Method

### Overall Architecture

In EG3D, training first maps one reference image into latent space. Adaptive Target Construction supplies the forgetting supervision for LEGATO-X; the base LEGATO retains the existing target construction. The Continuous Unlearning Adapter operates on intermediate features in the frozen synthesis network, with a Trajectory Consistency Constraint applied along the same trajectory. At inference time, the generator renders the input latent code using the trained adapters, without reconstructing the training target or evaluating the training loss.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Reference image to latent code"] --> B["Adaptive Target Construction"]
    B -->|Training supervision| C["Continuous Unlearning Adapter"]
    W["Generation latent code and camera pose"] --> C
    C -->|Training trajectory| D["Trajectory Consistency Constraint"]
    C -->|Inference| E["Generated image"]
```

### Key Designs

**1. Adaptive Target Construction: use local geometry rather than a uniform shift**

LEGATO-X's Adaptive Geometry-Induced Target Construction (AGTC) samples a neighborhood around the source latent code and uses principal component analysis to estimate a local tangent subspace. The source code and global mean latent code define a candidate direction, but moving along axes of local variation might primarily alter the appearance of the same identity. The method therefore takes the component outside the tangent subspace and blends it with GUIDE's unlearning direction to stabilize it. The estimated subspace is a proxy derived from neighboring codes, not a directly observed identity boundary.

The displacement also adapts to the neighborhood: the stronger the original candidate direction projects onto the tangent subspace, the closer the target distance moves to a preset lower bound, rather than automatically increasing the displacement. This distance determines the training target; it is not the ODE step size that controls how hidden states are updated. The frozen generator turns the target latent code into a supervision output. Training asks the adapted generator to approach that output at the original code, comparing outputs at the same camera pose.

**2. Continuous Unlearning Adapter: change only the feature flow between synthesis stages**

An adapter takes the hidden state produced by a frozen synthesis layer, uses a learnable vector field $f(h(t),t,\theta)$ to specify the state's rate of change at time $t$, and passes the integrated state to the rest of the network. LEGATO trains only the neural ordinary differential equation (ODE) adapters inserted into the frozen generator, modeling identity unlearning as a continuous transformation of intermediate features. Time is an artificial integration coordinate, not the training epoch or a video timeline. This process neither deletes nor rewrites the base generator parameters.

With explicit Euler, each update multiplies the rate given by the vector field at the current state by the step size, then adds it to that state. The step size thus has a direct role in the computation, but it is not a globally monotonic measure of privacy: successive updates change the states visited, and stronger transformations can degrade other outputs. Theorem 1 states that the solution map is continuously differentiable ($C^1$) if it is defined and the vector field and its state and parameter derivatives are jointly continuous. This conditional result for the continuous model proves neither numerical accuracy nor monotonic improvements in identity scores or image quality along the trajectory.

**3. Trajectory Consistency Constraint: regularize neighboring rates rather than freezing features**

States at neighboring steps can keep moving smoothly, but the vector field that directs their movement should not change abruptly. The trajectory consistency constraint (TC) compares neighboring vector-field outputs along the solver trajectory and sums the squared norms of their differences. Here $j$ is a discrete index and $t_j$ is its corresponding time. The expression restates Eq. (13) with indexed times.

$$
\mathcal L_{\mathrm{TC}}=\sum_{j=0}^{T-1}\left\|f(h_{j+1},t_{j+1},\theta)-f(h_j,t_j,\theta)\right\|_2^2.
$$

The penalty targets differences in rates, not the rates themselves, so movement toward the forgetting target is still possible. It constrains updates near the trajectories observed during training, not global smoothness across every input. A separate retention loss is needed to preserve outputs for other identities.

### Loss & Training

The objective sums the forgetting, retention, and TC terms. The forgetting term aligns the adapted generator's source output with the frozen generator's target output. The retention term compares both generators on the same retained latent code, obtained by passing random noise through EG3D's mapping network. One branch allows specified inputs to change, while the other provides an unchanged reference for unrelated inputs. Training uses the adjoint sensitivity method for back-propagation rather than storing every forward integration state. Inference uses only the forward solve and generation.

## Key Experimental Results

### Main Results

Table 1 distinguishes randomly generated reference samples, in-domain FFHQ, and out-of-domain CelebAHQ. The out-of-domain setting is where additional photos of the same identity support a multi-image test. ID uses CurricularFace to compare the identity similarity of images generated from the same latent code before and after unlearning; IDavg averages similarity in the multi-image test. FIDpre compares generated distributions before and after unlearning, while ΔFIDreal measures the change in FID relative to real FFHQ images. The table below reports only means or point estimates from Table 1. Lower is better in every column.

| Method | Random ID | Random FIDpre | FFHQ ID | FFHQ FIDpre | CelebAHQ ID | CelebAHQ IDavg | CelebAHQ FIDpre | CelebAHQ ΔFIDreal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GUIDE | 0.10 | 10.29 | 0.06 | 7.77 | 0.02 | 0.23 | 7.44 | 3.36 |
| ROVER | 0.08 | 10.08 | 0.04 | 7.45 | -0.01 | 0.19 | 7.41 | 3.20 |
| DoCo | -0.03 | 16.59 | 0.02 | 12.23 | -0.03 | 0.16 | 11.19 | 5.73 |
| LoRA | 0.12 | 10.80 | -0.02 | 6.95 | -0.01 | 0.16 | 7.08 | 2.22 |
| LEGATO | -0.07 | 8.76 | 0.00 | 6.12 | 0.00 | 0.18 | 6.09 | 1.78 |
| LEGATO-X | -0.09 | 8.60 | -0.01 | 5.41 | -0.05 | 0.09 | 5.78 | 0.69 |

On CelebAHQ, LEGATO-X reduces multi-image identity similarity from 0.18 to 0.09 relative to the base version, while reducing FIDpre from 6.09 to 5.78. Not every identity metric favors the method: LoRA still reports a lower single-image ID on FFHQ, and the base version's multi-image similarity on CelebAHQ is higher than that of DoCo and LoRA. In Fig. 4, LEGATO updates 1.51M parameters versus GUIDE's 28.20M, with average parameter update times of 1.6 ms and 4.9 ms per epoch, respectively. These are not end-to-end training times.

### Ablation Study

The following comes from Table 4 on CelebAHQ. The first row uses neither neural ODE nor TC. Table 4 does not independently remove AGTC, so it is not an ablation of the LEGATO-X target construction.

| Neural ODE | TC | ID | IDavg | FIDpre | ΔFIDreal |
|---|---|---:|---:|---:|---:|
| No | No | 0.02 | 0.23 | 7.44 | 3.36 |
| Yes | No | -0.02 | 0.16 | 6.88 | 2.20 |
| Yes | Yes | 0.00 | 0.18 | 6.09 | 1.78 |

Adding TC lowers both FID metrics but slightly raises both identity similarity metrics. Its direct benefit is therefore retention, not an unconditional improvement in forgetting. Fig. 7 also locates the more stable retention loss late in training (epochs 800–1000).

### Key Findings

- Table 3 fixes the number of vector-field evaluations at 4 and changes the step size. The integration span changes along with it, so this is a sensitivity test of unlearning strength, not a numerical convergence comparison at a fixed endpoint. FIDpre is 6.09 at a step size of 0.40 and rises to 8.62 at 1.60, even as multi-image IDavg falls from 0.18 to 0.12.
- Table 2 extends the tests to pixel-space diffusion, latent-space diffusion, and conditional flow matching, but metrics from different tasks should not be pooled into one leaderboard. For example, on CelebAHQ latent-space diffusion, LEGATO's FIDpre is 50.65, lower than GA's 156.05, while its IDavg is 0.55, higher than GA's 0.42.
- Fig. 5 compares joint unlearning of 5 to 100 identities on CelebAHQ. The results support feasibility at these tested scales but do not establish when neighborhoods will start to interfere at larger scales.

## Highlights & Insights

- Target displacement answers where training should steer the model; solver step size answers how much the features change during a forward pass. Sweeping the two separately makes it easier to diagnose problems than reporting a single notion of overall forgetting strength.
- TC compares local rates rather than locking the hidden state in place. This explains how it can coexist with nonzero displacement and suggests measuring how both retention loss and target metrics evolve during training.
- Multi-image metrics can reveal residual similarity missed by tests on a single reference image. For other privacy tasks, the same evaluation principle suggests separating training references from independent samples of the same entity and reporting non-target distribution quality separately.

## Limitations & Future Work

- This method reduces output similarity along an adapted generation path. It is not equivalent to retraining without the contribution of the relevant data. Neither low similarity under an identity encoder nor good population-level FID constitutes a formal privacy guarantee.
- The supplementary material cited in the main text is not included in the local text cache. This note uses only the theorem conditions, experiments, and figures and tables available in the main text; it does not reconstruct the proof, full implementation settings, or supplementary ablations.
- Future work could report fixed-endpoint solver error separately from variable-endpoint forgetting strength, and stratify multi-image retention and forgetting results by target to see whether the means obscure individual variation.

## Related Work & Insights

- **vs GUIDE**: Both use a single reference image and a replacement target. GUIDE updates the full model; LEGATO freezes the generator, changes its outputs through adapters, and exposes the step size as an observable control.
- **vs the parameter-matched LoRA-style residual adapter**: Both train relatively few parameters. The comparison in Table 1 helps test whether parameter reduction alone accounts for the benefit. The transformations differ in more than a single switch, however, so the gap cannot be attributed entirely to continuity.

## Rating

- Novelty: 4/5. Applying continuous dynamics and retention constraints to suppress outputs for a specified identity is a clear design departure.
- Experimental Thoroughness: 4/5. The evaluation covers multi-image tests, out-of-domain data, multiple backbones, and ablations, but not formal privacy validation.
- Writing Quality: 4/5. The method and ablations inform each other, but some overall claims are stronger than the metric-by-metric results.
- Value: 4/5. The framework offers a way to tune and evaluate identity unlearning without retraining the generator.

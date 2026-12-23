---
title: >-
  [Paper Note] The Invisible Hand of Physics: When Video Diffusion Models Know More Than They Show
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][Video Generation][Video Diffusion Models] Probing reverse-sampling trajectories reveals that video diffusion models linearly encode physical plausibility and quantitative dynamics as an emergent byproduct of generative denoising.
tags:
  - NeurIPS 2026
  - Video Generation
  - Video Diffusion Models
  - Intuitive Physics
  - Probing
date: 2026-10-30
content_hash: 4c979d38c6422d1a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/the_invisible_hand_of_physics_when_video_diffusion_models_know_more_than_they_sh/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/the_invisible_hand_of_physics_when_video_diffusion_models_know_more_than_they_sh/) for clean math rendering, diagrams, and cross-venue search.

# The Invisible Hand of Physics: When Video Diffusion Models Know More Than They Show

**Conference**: NeurIPS 2026  
**arXiv**: [2606.05328](https://arxiv.org/abs/2606.05328)  
**Paper**: [https://arxiv.org/abs/2606.05328](https://arxiv.org/abs/2606.05328)  
**Code**: [https://github.com/parsa-esmati/video-diffusion-physics](https://github.com/parsa-esmati/video-diffusion-physics)  
**Area**: Video Generation  
**Keywords**: Video Diffusion Models, Intuitive Physics, Reverse Sampling Trajectories, Linear Probing, World Simulators  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/the_invisible_hand_of_physics_when_video_diffusion_models_know_more_than_they_sh/](https://en.papernotes.org/NeurIPS2026/video_generation/the_invisible_hand_of_physics_when_video_diffusion_models_know_more_than_they_sh/)  

## TL;DR
After approximately inverting a given video, linear probes can read out physical plausibility and some initial motion parameters from frozen video diffusion transformers; WAN-1.3B reaches 81.27% per-video classification accuracy across IntPhys and InfLevel combined.

## Background & Motivation
Video generators such as Sora, Veo, and Cosmos can synthesize visually coherent motion, but realistic images do not mean that an occluded object persists, collisions respect physical constraints, or familiar dynamics generalize to new scenes. Unlike V-JEPA, which learns by predicting representations, the generators studied here denoise in the latent space of a reconstruction-trained variational autoencoder (VAE). They receive no direct supervision for these physical judgments.

The challenge is obtaining internal states for a particular video whose plausibility is known. Randomly noising its clean latent gives an input at a chosen noise level, but it need not lie on the deterministic sampling trajectory for that video, especially at high noise. **Core idea: follow the frozen model's own velocity field backward, then ask separately where physical information is readable and which block perturbations change the probe scores of generated videos.**

## Method

### Overall Architecture
Given a labeled video, encode it with the model's VAE and use explicit reverse sampling to recover an approximate latent trajectory. Block activations along the way feed linear probing; the recovered noise feeds a separate experiment, which generates baseline and perturbed videos from the same starting point for block intervention and probe-surprise scoring. The generator stays frozen in both branches.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Labeled video<br/>VAE encoding"] --> B["Explicit Reverse Sampling"]
    B -->|Activations by step and block| C["Linear Probing"]
    B -->|Recovered noise| D["Block Intervention and<br/>Probe-Surprise Scoring"]
    C -->|Trained classification probe| D
    C --> E["Held-out accuracy and R²"]
    D --> F["Score change from baseline"]
```

### Key Designs

**1. Explicit Reverse Sampling: recover a trajectory for a known video**

The forward flow follows the learned velocity field from noise at $t=0$ to clean video at $t=1$. Exactly undoing a forward Euler update requires evaluating the velocity at the unknown previous state, producing an implicit equation. Instead, the method evaluates the velocity at the known endpoint and takes a step backward in time (Eq. 4):

$$
\mathbf{Z}_{t_k}=\mathbf{Z}_{t_{k+1}}-\Delta t_k\,v_\theta(\mathbf{Z}_{t_{k+1}},t_{k+1}).
$$

Explicit Euler uses one network evaluation per step; the Heun predictor–corrector used for comparison does not share that single-evaluation cost. Appendix A compares explicit Euler with the implicit inverse of forward Euler from the same clean endpoint on a uniform grid. With a velocity field continuously differentiable in state and time, Lipschitz in state, and with a bounded rate of change along the relevant flow, the local discrepancy is $O(h^2)$ and the accumulated discrepancy is $O(h)$. This does not prove anything about probe accuracy or physical validity. Forward resampling gives a similar-looking video, but this empirical endpoint check cannot certify the intermediate states.

**2. Linear Probing: locate where and when physical information is readable**

Mean-pool each Transformer block's output over tokens at each inversion step, and fit a separate linear classifier for every block–step combination. The per-video protocol classifies one clip in isolation; the pairwise protocol selects the less plausible clip from two matched clips. These accuracies are not interchangeable. For controlled parabolic motion, the authors also fit separate linear regressors for initial position $x_0$ and initial velocity $v_0$ from single-block outputs at $t=0.5$, reporting the best block for each target. A successful readout does not show that the model explicitly computes equations of motion.

**3. Block Intervention and Probe-Surprise Scoring: compare outputs from the same starting point**

From the same recovered noise, generate a baseline without intervention and a second video with the chosen block's output perturbed at every denoising step. Gaussian noise is scaled by each token's standard deviation across features, at strength $\alpha=0.5$. Re-invert both generated videos and score them with the trained probe: at each scoring step, surprise is the implausible logit minus the plausible logit. The multi-step definition averages over scoring steps, and the shift $\Delta_b$ subtracts the baseline average from the perturbed average. A positive shift means the probe judges the perturbed video less plausible; it is neither a human rating nor proof that the block is indispensable to a physical mechanism. Figure 5 and Appendix F specify the step-50 probe for the main intervention run.

### Loss & Training
The default inversion uses 100 steps and a CFG scale of 1.0. Appendix F describes a fixed seed of 42 for splitting scene-level features from the datasets' original validation or development sets into 60% training and 40% held-out data. Classification probes use Adam and cross-entropy for 50 epochs, with learning rate $10^{-3}$ and batch size 4. Videos are resized to $256\times256$ by default; WAN and CogVideoX use 81 frames and LTX uses 97. Each job runs on one NVIDIA GH200 (96 GB).

## Key Experimental Results

### Main Results
Figure 2 compares per-video probe accuracy averaged over blocks at $t=0.5$; the main values below pool categories from IntPhys and InfLevel rather than reporting IntPhys alone. Its error bars show the standard error of the mean across 5 seeds. Each of the three diffusion models beats all four representation encoders on the combined average; in the matched-pair protocol of Figure 3, the diffusion models match or exceed these encoders. This lead does not carry over to the harder IntPhys 2 benchmark.

| Comparison | Per-video accuracy (%) | Scope |
|---|---:|---|
| WAN-1.3B | 81.27 | IntPhys and InfLevel combined |
| V-JEPA 2 ViT-L | 71.36 | Same combined protocol |
| Input VAE latents across the three models | About 50 | Same combined protocol, near chance |
| Diffusion models and representation encoders on IntPhys 2 | About 55–68 | Appendix D reports by condition; the two model groups are broadly comparable |

### Ablation Study
Figures 8–9 vary the number of inversion steps or the solver for WAN-1.3B. Figure 8 reports accuracy as a fraction; the table converts it to a percentage. This is a different statistic from the 81.27% average across both benchmarks in Figure 2.

| Inversion configuration | Per-video probe result in Figures 8–9 | Interpretation |
|---|---|---|
| Euler, 20 steps | 57% | Only mild reconstruction loss, but the probe is near chance |
| Euler, 40 steps | Most of the loss recovered | The curve then levels off; the text does not give an exact value |
| Euler, 100 steps | 82% | High-step reference point in Figure 8 |
| Heun, 20 steps | Better than Euler at 20 steps | Partial recovery; equal steps do not mean equal network-evaluation budgets |

Motion-parameter regression in Figure 6 is a separate experiment, not part of the step-count ablation. The caption reports 1.00 for initial position, whereas §4.4 gives only ≥0.99; the table uses the lower bound supported by both. $R^2$ is dimensionless, not an accuracy.

| Model | Initial position $x_0$ ($R^2$) | Initial velocity $v_0$ ($R^2$) |
|---|---:|---:|
| WAN-1.3B | ≥0.99 | 0.88 |
| CogVideoX-2B | ≥0.99 | ≥0.99 |
| LTX-2B | ≥0.99 | ≥0.99 |

### Key Findings
- **Readability and intervention sensitivity differ.** In Figure 4, the best block exceeds 76% for every model at every tested nonzero noise level. WAN peaks at 88.90%, distinct from Figure 2's block average. The strongest blocks tend to be in the intermediate-to-late range: WAN 22, CogVideoX 21, and LTX 17. In Figure 5, WAN is most sensitive early (blocks 0–8, peaking around 3–5), CogVideoX is also most sensitive early, and LTX has both early and late peaks. The text explicitly reports that the WAN block sweep used 180 plausible scenes.
- **Reconstruction quality is not a trajectory check.** A coarse solver can preserve a visually similar endpoint while sharply weakening the linearly readable signal. The Heun comparison supports the interpretation that trajectory fidelity matters, but does not isolate all other factors or prove that only the exact continuous trajectory carries the signal.

## Highlights & Insights
- **Input information is not the same as readout.** VAE probes are near chance and the t-SNE plots in Appendix C show no clear separation. This supports the claim that the DiT makes relevant cues easier to read out linearly, not that the VAE contains no relevant information.
- **The width trend is not a controlled ablation.** WAN, CogVideoX, and LTX have hidden widths of 1536, 1920, and 2048. WAN's binary signal is easier to read but its initial-velocity regression is weaker. The architectures and training differ in more than width, so the results do not establish that narrower models understand physics better or that wider models spend capacity on texture.

## Limitations & Future Work
- Inversion is a numerical approximation and fine-grained conclusions depend on step size. A good reconstruction does not certify the intermediate activations.
- Probing and intervention both depend on a classifier as a surrogate. Perturbations can change general video quality, so a score shift does not establish that a specific law was violated. Results on controlled datasets do not establish open-world generation ability.
- Using the readout for physics-aware guidance is proposed future work, not an improvement to generation demonstrated in the paper.

## Related Work & Insights
- **vs V-JEPA / V-JEPA 2**: V-JEPA learns representations by predicting in latent space. This paper compares linear readouts from frozen generators, not the models' ability to generate physically plausible videos. VideoMAE instead uses masked reconstruction.
- **vs Tang et al. (2026)**: The concurrent work directly noises clean latents; this paper follows the learned velocity field to approximate the trajectory associated with a given video. Appendix A does not guarantee that every recovered state lies exactly on the continuous trajectory.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Reverse-trajectory probing of physical plausibility cues in frozen diffusion models]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across three leading video DiTs, standard cognitive benchmarks, continuous simulation regression, and causal interventions]
- Writing Quality: ⭐⭐⭐⭐⭐ [Numerical error analysis and experimental diagnostics complement each other]
- Value: ⭐⭐⭐⭐⭐ [Provides a diagnostic for separating internal representations from generated behavior]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] The Surprising Effectiveness of Video Diffusion Models for Hand Motion Reconstruction](the_surprising_effectiveness_of_video_diffusion_models_for_hand_motion_reconstru.md)
- [\[ICLR 2026\] LikePhys: Evaluating Intuitive Physics Understanding in Video Diffusion Models via Likelihood Preference](../../ICLR2026/video_generation/likephys_evaluating_intuitive_physics_understanding_in_video_diffusion_models_vi.md)
- [\[NeurIPS 2026\] Do Joint Audio-Video Generation Models Understand Physics?](do_joint_audio_video_generation_models_understand_physics.md)
- [\[NeurIPS 2026\] Q-ARVD: Quantizing Autoregressive Video Diffusion Models](https://en.papernotes.org/NeurIPS2026/video_generation/q-arvd_quantizing_autoregressive_video_diffusion_models/)
- [\[CVPR 2026\] When Numbers Speak: Aligning Textual Numerals and Visual Instances in Text-to-Video Diffusion Models](../../CVPR2026/video_generation/when_numbers_speak_aligning_textual_numerals_and_visual_instances_in_text-to-vid.md)

</div>

<!-- RELATED:END -->

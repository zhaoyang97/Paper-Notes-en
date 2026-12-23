---
title: >-
  [Paper Note] Stealthy in Semantics, Antagonistic in Space: Attacking Visible-Infrared Object Detectors via Object-Level Misalignment
description: >-
  [AAAI 2027 (acceptance self-reported by the authors)][Segmentation][visible-infrared object detection] CamoShift combines a Semantic Camouflage Module (SCM), an Object-level Spatial Decoupling Module (OSDM), and a stop-gradient Harmonic Adversarial loss (HarAdv) to break object-level cross-modal alignment in visible-infrared detectors, achieving 57.32%–65.84% Strict-ASR against COMO across DroneVehicle, M3FD, LLVIP, and VEDAI while reaching 0.9745 SSIM on DroneVehicle.
tags:
  - "AAAI 2027 (acceptance self-reported by the authors)"
  - "Segmentation"
  - "visible-infrared object detection"
  - "physical adversarial patch"
  - "cross-modal spatial decoupling"
  - "semantic camouflage"
  - "harmonic adversarial loss"
content_hash: 0c0f249fe90fbd14
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/segmentation/stealthy_in_semantics_antagonistic_in_space_attacking_visible-infrared_object_de/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/segmentation/stealthy_in_semantics_antagonistic_in_space_attacking_visible-infrared_object_de/) for clean math rendering, diagrams, and cross-venue search.

# Stealthy in Semantics, Antagonistic in Space: Attacking Visible-Infrared Object Detectors via Object-Level Misalignment

**Conference**: AAAI 2027 (acceptance self-reported by the authors)  
**arXiv**: [2609.18133](https://arxiv.org/abs/2609.18133)  
**Area**: Segmentation  
**Keywords**: visible-infrared object detection, physical adversarial patch, cross-modal spatial decoupling, semantic camouflage, harmonic adversarial loss  
**Web**: [https://en.papernotes.org/AAAI2027/segmentation/stealthy_in_semantics_antagonistic_in_space_attacking_visible-infrared_object_de/](https://en.papernotes.org/AAAI2027/segmentation/stealthy_in_semantics_antagonistic_in_space_attacking_visible-infrared_object_de/)  

## TL;DR

CamoShift combines a Semantic Camouflage Module (SCM), an Object-level Spatial Decoupling Module (OSDM), and a stop-gradient Harmonic Adversarial loss (HarAdv) to break object-level cross-modal alignment in visible-infrared detectors, achieving 57.32%–65.84% Strict-ASR against COMO across DroneVehicle, M3FD, LLVIP, and VEDAI while reaching 0.9745 SSIM on DroneVehicle.

## Background & Motivation

Visible-infrared (RGB-IR) object detectors pair fine visual textures with weather-resilient thermal cues, making them attractive for UAV surveillance and autonomous driving. Existing cross-modal physical patch attacks (such as UNIPatch, TOUAP, and CDUPatch) suffer from two weaknesses: to induce strong infrared contrast they rely on conspicuous high-contrast patterns that humans immediately spot, and they assume strict spatial alignment between modalities, confining perturbations to corrupting appearance inside the same bounding box.

Because modern fusion detectors (e.g., C2Former and COMO) continue to associate visible and infrared cues at the same spatial location, appearance corruption alone often leaves substantial residual mAP50. Crucially, existing alignment modules treat RGB-IR misalignment as a global camera calibration offset, implicitly relying on strict object-level correspondence. If an attacker shifts target evidence in one modality at the object level, the fusion network is forced to aggregate real target features with conflicting background cues, undermining fusion structurally.

**Core idea: combine a host-matched semantic camouflage patch with a scale-aware object-level infrared shift, balanced by a stop-gradient harmonic adversarial loss so the attack stays visually stealthy while inducing severe cross-modal feature antagonism.**

## Method

### Overall Architecture

Given an aligned RGB-IR image pair $(I^v, I^{ir})$ and target box $b_o$, CamoShift jointly optimizes a learnable visible patch $P^v$ and an infrared offset generator $G_\theta$. First, SCM synthesizes a visually natural patch anchored to the host object and maps it to a valid infrared patch via an empirical RGB-IR adapter $F_A$. Next, OSDM assigns the target to an FPN pyramid level by scale, predicts a bounded offset, removes the original infrared target via LaMa inpainting, and pastes the shifted target back with a Gaussian soft mask to break object-level alignment. Finally, HarAdv dynamically reweights the combined attack and cost branches under Expectation Over Transformation (EOT).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Aligned RGB-IR Pair +<br/>Target Box b_o"] --> B["Semantic Camouflage Module (SCM)<br/>Style/Content/Color Constraints + RGB-IR Adapter"]
    B --> C["Object-level Spatial Decoupling (OSDM)<br/>FPN Scale-Aware Offset + LaMa Inpainting"]
    C --> D["RGB-IR Detector Forward<br/>Residual Scores & Fused Features"]
    D --> E["Harmonic Adversarial Loss (HarAdv)<br/>Stop-Gradient Cross-Branch Balancing"]
    E -->|EOT Backprop to Patch & Offset Generator| B
```

### Key Designs

**1. Semantic Camouflage Module (SCM): blending into host surfaces while maintaining thermal efficacy**

High-contrast cross-modal patches are easy for humans to notice, whereas pure RGB camouflage attacks fail in the thermal branch. Using pretrained VGG features, SCM combines a Gram-matrix style loss $\mathcal{L}_{\text{sty}}$ against a natural reference texture (e.g., rust, dried mud, urban camo), a content loss $\mathcal{L}_{\text{cnt}}$ anchored to the host crop, and a color statistics loss $\mathcal{L}_{\text{col}}$ matching spatial mean and standard deviation, together with total variation, SSIM, and LPIPS terms to form $\mathcal{L}_{\text{cost}}^{\text{SCM}}$.

Rather than acting merely as a visual regularizer, SCM maps the visible patch into the infrared branch via an empirical RGB-IR adapter $P^{ir} = F_A(P^v)$ and minimizes residual target detection confidence $\mathcal{L}_{\text{att}}^{\text{SCM}} = \frac{1}{|Q_o|}\sum_{k\in Q_o} s_k p_k(c_o)$ on the aligned patched pair, establishing a stealthy, cross-modally active attack state for OSDM.

**2. Object-level Spatial Decoupling Module (OSDM): scale-aware infrared shifting to break fusion priors**

OSDM shifts target evidence solely in the infrared branch (modeling local RGB-IR mismatch from exposure, frame-rate, or readout differences in moving scenes). It assigns each object to an FPN level $l_{\text{sel}}$ with stride $s_l \in \{8,16,32\}$ based on $\sqrt{w_o h_o}$ and predicts a bounded offset $\Delta d_o = \alpha s_{l_{\text{sel}}}\tanh(G_\theta(z_o))$ ($\alpha=1.5$) from its RoI feature, ensuring the shift crosses the feature-map grid boundary while remaining visually small in image space.

To avoid holes or sharp edges, OSDM inpaints the original infrared target with LaMa and pastes the shifted target using a Gaussian-smoothed mask $M_o^s$. Its attack loss $\mathcal{L}_{\text{att}}^{\text{OSDM}}$ jointly suppresses detection confidence over both original and shifted boxes ($\mathcal{L}_{\text{det}}^{\text{OSDM}}$), lowers RGB-IR cosine similarity at the original location ($\mathcal{L}_{\text{dis}}$), and flattens fused feature concentration across the union of both regions ($\mathcal{L}_{\text{flat}} = \text{Std}(\Phi^{\text{fus}}_{R_o \cup R_o^\Delta})$), while its cost term $\mathcal{L}_{\text{cost}}^{\text{OSDM}} = \lambda_{\text{reg}} \|\Delta d_o\|_1 / s_{l_{\text{sel}}}$ encourages the smallest effective displacement.

**3. Harmonic Adversarial Loss (HarAdv): stop-gradient dynamic weighting between attack and stealth**

Fixed linear combinations of total attack loss $\mathcal{L}_{\text{att}} = \omega_s \mathcal{L}_{\text{att}}^{\text{SCM}} + \omega_o \mathcal{L}_{\text{att}}^{\text{OSDM}}$ and total cost $\mathcal{L}_{\text{cost}} = \rho_s \mathcal{L}_{\text{cost}}^{\text{SCM}} + \rho_o \mathcal{L}_{\text{cost}}^{\text{OSDM}}$ destabilize as the trade-off shifts during optimization. HarAdv introduces cross-adaptive harmonic weights:

$$\beta_{\text{att}} = \exp\!\left(-\frac{\text{sg}(\mathcal{L}_{\text{cost}})}{T_{\text{cost}}}\right), \quad \beta_{\text{cost}} = \exp\!\left(-\frac{\text{sg}(\mathcal{L}_{\text{att}})}{T_{\text{att}}}\right), \quad \mathcal{L}_{\text{HarAdv}} = (1+\beta_{\text{att}})\mathcal{L}_{\text{att}} + \lambda_h(1+\beta_{\text{cost}})\mathcal{L}_{\text{cost}}$$

When attack strength grows at the expense of camouflage, $\beta_{\text{att}}$ drops and optimization prioritizes stealth; when stealth is high but detections persist, $\beta_{\text{cost}}$ drops to emphasize attack strength. The authors explicitly show why `stop-gradient` ($\text{sg}(\cdot)$) is essential: without it, the leaked term $\mathcal{L}_{\text{att}} \frac{\partial \beta_{\text{att}}}{\partial W}$ incentivizes increasing $\mathcal{L}_{\text{cost}}$ just to shrink $\beta_{\text{att}}$, ruining camouflage.

### Loss & Training

The visible patch $P^v$ and offset generator $G_\theta$ are jointly optimized in PyTorch with Adam for 50 epochs by minimizing the expected HarAdv loss under EOT transformations; the final infrared patch is produced by $F_A$ from the optimized visible patch. To prevent trivial box relocation from counting as success, the authors introduce **Strict-ASR**, requiring zero matched predictions at both the original box $b_o$ and the shifted box $b_o^\Delta$ (reducing to conventional ASR for non-shifting baselines).

## Key Experimental Results

### Main Results

Comparison across four RGB-IR datasets (patches optimized on COMO and evaluated on YOLOv8, C2Former, and COMO), reporting **Strict-ASR (%) ↑ / post-attack mAP50 (%) ↓**:

| Method | DroneVehicle (COMO) | M3FD (COMO) | LLVIP (COMO) | VEDAI (COMO) | DroneVehicle (YOLOv8) | DroneVehicle (C2Former) |
|--------|---------------------|-------------|--------------|--------------|-----------------------|-------------------------|
| Clean (mAP50) | 88.14 | 85.78 | 92.80 | 86.27 | 84.09 | 91.03 |
| AdvCam† | 53.74 / 67.22 | 41.23 / 64.23 | 32.70 / 80.35 | 56.40 / 73.99 | 43.39 / 70.23 | 60.15 / 70.05 |
| HOTCOLD† | 62.70 / 54.01 | 29.79 / 76.00 | 35.38 / 78.54 | 38.39 / 78.23 | 47.21 / 61.54 | 59.37 / 58.78 |
| UNIPatch | 39.06 / 71.46 | 51.16 / 59.81 | 22.84 / 82.03 | 53.51 / 69.64 | 51.20 / 62.98 | 41.08 / 75.13 |
| TOUAP | 48.02 / 68.19 | 44.28 / 58.47 | 20.09 / 84.62 | 51.66 / 65.99 | 34.07 / 72.64 | 48.99 / 72.97 |
| CDUPatch | 54.54 / 42.53 | 44.40 / 60.59 | 24.29 / 82.24 | 49.76 / 64.22 | 51.64 / 60.52 | 56.60 / 68.90 |
| **CamoShift (ours)** | **64.23 / 21.81** | **65.84 / 28.71** | **57.32 / 25.62** | **62.50 / 33.45** | **78.44 / 20.26** | **86.96 / 19.40** |

### Ablation Study

Component-wise ablation on DroneVehicle with COMO covering the RGB-IR adapter (IR-Ada), semantic camouflage (Camo), spatial decoupling (Spat/OSDM), and harmonic loss (HarAdv):

| Configuration | Strict-ASR (%) ↑ | SSIM ↑ | Observation |
|---------------|------------------|--------|-------------|
| Base visible patch only | 32.3 | 0.972 | Infrared branch remains intact; weak attack |
| + IR-Ada | 53.1 | 0.892 | Cross-modal attack works, but visual quality drops sharply |
| + IR-Ada + Camo | 44.2 | 0.937 | Restores visual stealth, but constrains attack strength |
| + IR-Ada + Camo + Spat (OSDM) | 60.2 | 0.923 | Breaking object-level alignment jumps Strict-ASR by +16.0 pts |
| **Full (+ HarAdv)** | **64.2** | **0.975** | Simultaneously achieves best attack strength and stealth |

### Key Findings

- **Spatial decoupling drives the core attack gain**: adding camouflage initially lowers Strict-ASR from 53.1% to 44.2%, whereas enabling OSDM lifts it to 60.2% and adding HarAdv reaches 64.2% Strict-ASR alongside 0.975 SSIM—confirming that disrupting cross-modal correspondence is far more destructive than stronger aligned texture noise.
- **Superior stealth across styles**: on DroneVehicle with COMO, CamoShift achieves 0.9745 SSIM and 0.0648 LPIPS, outperforming both CDUPatch (0.9464 / 0.0920) and single-modal AdvCam (0.9476 / 0.0938); across rust, dried mud, urban camo, and floral styles, Strict-ASR stays tightly clustered at 65.28%–66.21%.
- **Strong transferability and defense resilience**: patches optimized on YOLOv8 transfer to C2Former at 90.61% Strict-ASR and COMO at 59.26%; against adversarial training, feature denoising, and input purification on DroneVehicle (YOLOv8), Strict-ASR remains 52.1%, 73.3%, and 74.5% (vs. 78.4% undefended).

## Highlights & Insights

- **Targets a structural blind spot of multimodal fusion**: instead of fighting both modalities inside an aligned box, CamoShift exploits the object-level alignment prior assumed by fusion modules, using small scale-aware infrared shifts to trigger cross-modal feature conflict and flatten fused attention.
- **Strict-ASR and the stop-gradient proof**: requiring suppression at both original and shifted boxes rules out false successes from mere box displacement, while the gradient analysis cleanly exposes why un-detached dynamic cross-branch weighting creates a shortcut that degrades stealth.
- **Transferable direction**: pairing semantic camouflage with single-modality spatial decoupling naturally extends to auditing RGB-LiDAR or RGB-Depth 3D detectors that rely on rigid local cross-sensor registration.

## Limitations & Future Work

- **No real-world physical capture experiments**: OSDM synthesizes misaligned infrared images digitally via LaMa inpainting and soft-mask translation, and $F_A$ is an empirical RGB-IR mapping rather than a physical thermal simulation; real printed-patch and thermal-camera tests are not reported in the main paper.
- **Partial vulnerability to adversarial training**: adversarial training lowers DroneVehicle YOLOv8 Strict-ASR from 78.4% to 52.1%, leaving room to study physically realizable thermal-shifting setups and stronger adaptive attacks/defenses.
- **Code link pending**: the abstract states code and models will be released on GitHub, but no repository URL is provided in the paper yet.

## Related Work & Insights

- **vs CDUPatch / UNIPatch / TOUAP**: prior cross-modal patches optimize conspicuous high-contrast patterns inside aligned boxes, leaving COMO with 42.53%–84.62% post-attack mAP50 across the four benchmarks; CamoShift cuts retained mAP50 to 21.81%–33.45% with substantially better SSIM/LPIPS.
- **vs AdvCam / NAP**: single-modal camouflage patches look natural in RGB but lack effective infrared coupling and alignment disruption, allowing the complementary modality to rescue fusion detectors.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ First framework to jointly target visual stealth and object-level spatial decoupling against visible-infrared detectors, backed by a sharp HarAdv stop-gradient analysis.
- Experimental Thoroughness: ⭐⭐⭐⭐ Extensive evaluation across 4 datasets, 3 detectors, 11 baselines, ablations, camouflage styles, transferability, and 3 defenses, though real-world physical experiments are missing.
- Writing Quality: ⭐⭐⭐⭐ Clear motivation, modular decomposition, and mathematical exposition; only missing the public code URL and some training hyperparameters deferred to the supplement.
- Value: ⭐⭐⭐⭐ Exposes a shared structural vulnerability in cross-modal fusion detectors that directly informs robust multimodal fusion and defense design.

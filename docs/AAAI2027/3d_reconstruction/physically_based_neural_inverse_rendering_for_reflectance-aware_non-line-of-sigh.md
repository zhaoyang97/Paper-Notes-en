---
title: >-
  [Paper Note] Physically Based Neural Inverse Rendering for Reflectance-Aware Non-Line-of-Sight Reconstruction
description: >-
  [AAAI 2027][Interpretability directory][Inverse Rendering] Laboratory transient measurements are used to fit reflectance on fixed geometry.
tags:
  - AAAI 2027
  - Interpretability
  - Laboratory Imaging
  - Inverse Rendering
  - Reflectance
date: 2026-12-10
content_hash: 0f89d306de11d5ba
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/3d_reconstruction/physically_based_neural_inverse_rendering_for_reflectance-aware_non-line-of-sigh/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/3d_reconstruction/physically_based_neural_inverse_rendering_for_reflectance-aware_non-line-of-sigh/) for clean math rendering, diagrams, and cross-venue search.

# Physically Based Neural Inverse Rendering for Reflectance-Aware Non-Line-of-Sight Reconstruction

**Conference**: AAAI 2027 (acceptance author-reported only; not independently verified)  
**arXiv**: [2612.03146](https://arxiv.org/abs/2612.03146)  
**Area**: 3D Reconstruction & Rendering  
**Keywords**: laboratory imaging, inverse rendering, surface reflectance, transient imaging, reconstruction evaluation  
**Web**: [https://en.papernotes.org/AAAI2027/3d_reconstruction/physically_based_neural_inverse_rendering_for_reflectance-aware_non-line-of-sigh/](https://en.papernotes.org/AAAI2027/3d_reconstruction/physically_based_neural_inverse_rendering_for_reflectance-aware_non-line-of-sigh/)  

## TL;DR
The paper fits reflectance from indirect transient responses on fixed laboratory geometry. Its virtual-wave-domain variant improves structural similarity and transient overlap on a synthetic scene, but does not lead in peak signal-to-noise ratio.

## Background & Motivation
On an optics bench, geometrically identical spheres can produce different highlights because of surface finish. When a single brightness value has to explain both shape and reflectance in an indirect-light measurement, a material difference can be mistaken for a shape difference.
The measurement does not directly report each surface interaction along the light path, so several combinations of geometry and reflectance may explain the same response.

A scalar reconstruction can provide a reasonable geometric starting point without saying whether diffuse or specular reflection caused a stronger response. Conversely, varying geometry and material together from scratch lets errors be absorbed by both sets of variables.
The paper freezes geometry and asks a narrower question: under that constraint, can physically meaningful reflectance parameters explain more of the transient structure?

**Core idea**: Fix a directional geometry estimate, fit material with a differentiable physical response model, and account for the finite time intervals represented by histogram bins.

## Method

### Overall Architecture
Inputs are time-resolved indirect-light records from controlled scenes. **Directional Initialization** estimates intensity and normals; **Material on Frozen Geometry** describes surface reflectance on that support; **Transient Consistency** compares the response produced by the material model with the recorded data.
The outputs are intensity and reflectance maps of laboratory objects. The diagram summarizes the fitting relationship, not an acquisition or reproduction procedure.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Controlled transient records"] --> B["Directional Initialization"]
    B --> C["Material on Frozen Geometry"]
    C --> D["Transient Consistency"]
    A -. "Measured fitting reference" .-> D
    D --> E["Laboratory material maps"]
```

### Key Designs

**1. Directional Initialization: Retain normals as well as intensity**

A scalar inversion indicates where a response is stronger. The same intensity can come from differently oriented surfaces made of different materials; directional information allows at least part of the variation to be explained by surface normals.
The directional inversion therefore supplies related intensity and normal estimates as geometric support for subsequent material fitting.
It is not a material measurement. If the estimate lacks geometric support or has incorrect normals, the later stage does not recover that missing geometry.

The authors compare the time domain with a virtual-wave domain. The latter is a computational description of the same type of transient record, not an independent experimental observation.
Comparing representations can show whether an improvement depends on the chosen domain, but it does not add independent evidence of identifiability.

**2. Material on Frozen Geometry: Separate reflectance components from geometric support**

The paper fits geometry first, then freezes intensity and normals. It subsequently fits spatially varying diffuse albedo, specular weight, and roughness. The first two distinguish diffuse response from directional highlights; roughness describes the spread of the specular component.
This sequence prevents material fitting from changing geometry to explain residuals, but the material maps inherit any bias in the geometric initialization.

The surface response combines diffuse reflection with a microfacet model. Fitted parameters have physical meanings, but the laboratory objects have not necessarily been independently calibrated for those properties.
The resulting maps should be distinguished from material properties validated against ground truth; qualitative images from captured scenes are not quantitative reflectance labels.

**3. Transient Consistency: A histogram bin spans a finite time interval**

A differentiable forward model maps material parameters to responses that can be compared with measurements. The two domains share a description of surface scattering, with propagation expressed as a time delay in one and a phase change in the other.
The fit models only one interaction in the laboratory object region and ignores further reflections between objects.

A histogram bin collects a time interval, not a precise instant. The paper incorporates this finite temporal support rather than attributing a bin's response to an ideal surface of zero thickness.
This changes the response comparison: a small temporal difference need not register entirely as the abrupt appearance or disappearance of a bright bin. Table 2 compares the two approaches in the same scene.

### Loss & Training
With geometry fixed, optimization chiefly minimizes disagreement between rendered and recorded responses and regularizes the parameter maps for smoothness. Diffuse reflectance is fitted before the specular component is enabled, reducing the chance of attributing too much early intensity variation to highlights.
Captured scenes have no ground-truth material maps for supervision. Forward fitting and regularization narrow the solution space without proving that all recovered parameters are unique.

## Key Experimental Results

### Main Results
Cached Table 1: a synthetic laboratory scene containing a teapot, a sphere, and glass objects. PSNR, SSIM, and LPIPS compare intensity maps. T-IoU measures overlap between transient response volumes, not intersection over union for geometry or material maps.

| Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | T-IoU ↑ |
|---|---:|---:|---:|---:|
| SC-NLOS | 14.72 | 0.2415 | 0.6051 | 0.2584 |
| SC-NLOS++ | 13.59 | 0.2358 | 0.5893 | 0.4414 |
| Ours (virtual-wave domain) | 14.44 | 0.3837 | 0.5920 | 0.6948 |
| Ours (time domain) | 14.40 | 0.3613 | 0.5671 | 0.6469 |

SC-NLOS++ is an extension implemented by the authors for comparison, not an independently published reflectance-recovery baseline.
The domains do not rank identically on every metric: the virtual-wave domain scores higher on SSIM, while the time domain scores lower on LPIPS.

### Ablation Study
Cached Table 2: captured Teaser laboratory scene. T-IoU is computed over the entire transient volume. RMSE and MAE are root mean square error and mean absolute error, respectively.

| Config | T-IoU ↑ | RMSE ↓ | MAE ↓ |
|---|---:|---:|---:|
| NeTF | 0.6341 | 0.0933 | 0.0501 |
| Plack et al. | 0.4531 | 0.0951 | 0.0556 |
| Ours without the proposed sampling | 0.6589 | 0.1054 | 0.0539 |
| Ours, full virtual-wave variant | 0.7401 | 0.0415 | 0.0216 |

### Key Findings
- Synthetic-scene improvements are strongest for structure and transient overlap. SC-NLOS still leads the main table on PSNR at 14.72 dB.
- Without the proposed sampling on Teaser, T-IoU stays above both baselines but RMSE is worse than both. The metrics capture different kinds of disagreement.
- The tables cover different scenes. The difference between their numbers does not measure synthetic-to-captured generalization.

## Highlights & Insights
- Freezing geometry before explaining material shows why an improvement need not come from re-optimizing geometry. Intensity structure and geometric accuracy should be assessed separately.
- Treating finite time intervals as part of the measurement model explains why changing response fitting alone affects the ablation.

## Limitations & Future Work
- Fixed normals and geometry limit shape recovery. The sphere and teapot are not fully reconstructed in the synthetic experiment.
- The single-interaction assumption omits further reflections, whose contribution is also difficult to distinguish from noise.
- Quantitative evidence is concentrated in controlled scenes. Independently calibrated laboratory samples could test material error and uncertainty; the existing tables do not establish general accuracy.

## Related Work & Insights
- **vs SC-NLOS**: SC-NLOS emphasizes self-calibration and reconstruction. This work treats spatially varying reflectance on frozen geometry as an output.
- **vs NeTF**: Both fit transients, while this work emphasizes directional geometry initialization and physical constraints from a reflectance model.

## Rating
- Novelty: 4/5; makes spatially varying reflectance an explicit reconstruction target.
- Experimental Thoroughness: 3/5; synthetic comparisons and a captured-scene ablation are useful, but material ground truth is limited.
- Writing Quality: 4/5; clearly distinguishes the roles of geometry initialization and material fitting.
- Value: 4/5; clarifies why shape and material are hard to separate in controlled transient measurements.

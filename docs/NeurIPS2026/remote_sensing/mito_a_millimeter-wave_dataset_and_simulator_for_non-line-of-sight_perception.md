---
title: '[Paper Note] MITO: A Millimeter-Wave Dataset and Simulator for Non-Line-of-Sight
  Perception'
description: '[NeurIPS 2026][Remote Sensing][Millimeter-Wave Radar] MITO introduces the first
  millimeter-wave (mmWave) non-line-of-sight (NLOS) perception benchmark and open-source
  physical simulator for everyday objects, capturing 24 million raw radar frames and
  550 high-resolution 3D SAR images across 76 objects to enable occlusion-penetrating
  segmentation and Sim2Real shape classification.'
tags:
- NeurIPS 2026
- "Remote Sensing"
- Millimeter-Wave Radar
- Non-Line-of-Sight Perception
- Synthetic Aperture Radar
- Multi-Spectral Imaging
- Sim2Real
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/remote_sensing/mito_a_millimeter-wave_dataset_and_simulator_for_non-line-of-sight_perception/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/remote_sensing/mito_a_millimeter-wave_dataset_and_simulator_for_non-line-of-sight_perception/) for clean math rendering, diagrams, and cross-venue search.

# MITO: A Millimeter-Wave Dataset and Simulator for Non-Line-of-Sight Perception

**Conference**: NeurIPS 2026  
**arXiv**: [2502.10259](https://arxiv.org/abs/2502.10259)  
**Code**: [https://github.com/signalkinetics/MITO_Codebase](https://github.com/signalkinetics/MITO_Codebase)  
**Area**: Remote Sensing  
**Keywords**: Millimeter-Wave Radar, Non-Line-of-Sight Perception, Synthetic Aperture Radar, Multi-Spectral Imaging, Sim2Real  
**Web**: [https://en.papernotes.org/NeurIPS2026/remote_sensing/mito_a_millimeter-wave_dataset_and_simulator_for_non-line-of-sight_perception/](https://en.papernotes.org/NeurIPS2026/remote_sensing/mito_a_millimeter-wave_dataset_and_simulator_for_non-line-of-sight_perception/)  

## TL;DR
MITO introduces the first millimeter-wave (mmWave) non-line-of-sight (NLOS) perception benchmark and open-source physical simulator for everyday objects, capturing 24 million raw radar frames and 550 high-resolution 3D SAR images across 76 objects to enable occlusion-penetrating segmentation and Sim2Real shape classification.

## Background & Motivation
Modern robotic manipulation and autonomous perception pipelines rely heavily on optical sensors such as RGB cameras and LiDARs. However, visible light perception is fundamentally constrained to line-of-sight (LOS) conditions. Common real-world obstructions—such as cardboard boxes in packaging warehouses, fabric coverings, plastic packaging, or dense clutter—completely block optical rays, rendering conventional vision systems incapable of confirming e-commerce orders inside sealed containers, inspecting items for damage during shipping, or executing mechanical search in occluded environments.

Millimeter-wave (mmWave) radio frequency signals possess wavelengths on the order of millimeters, allowing them to traverse common non-metallic occluding materials and achieve non-line-of-sight (NLOS) imaging. Despite this physical advantage, adapting mmWave radar to general object perception faces steep bottlenecks: off-the-shelf radars have small physical antenna apertures, yielding poor spatial resolution; mmWave wavelengths are orders of magnitude longer than visible light, causing surface reflections to be dominated by strong specularity and edge diffraction rather than diffuse scattering; raw radar returns are complex-valued 3D volumetric fields lacking color; and the research community has lacked an everyday-object mmWave dataset, while existing commercial electromagnetic simulators cost tens of thousands of dollars and often simulate only metallic bodies.

This paper's angle of attack is to mount dual-frequency radars on an industrial robotic arm to physically synthesize a large aperture (SAR) for high-resolution imaging, while coupling 24 GHz penetration robustness with 77 GHz geometric sharpness and releasing a lightweight, open-source hybrid simulator. **Core idea: build MITO, the first everyday-object mmWave NLOS dataset via robot-assisted synthetic aperture 3D imaging, and develop an open-source hybrid physical simulator combining specular and edge reflections to unlock prompt-based zero-shot NLOS segmentation and Sim2Real geometric classification.**

## Method

### Overall Architecture
The MITO framework spans hardware data acquisition, 3D synthetic aperture radar (SAR) reconstruction, a multi-physics hybrid simulation engine, and downstream NLOS perception benchmarks (segmentation and classification). The hardware platform mounts dual mmWave radars (77 GHz and 24 GHz) alongside an RGB-D camera on a UR5e robotic arm end-effector. By traversing a planar grid trajectory, the system synthesizes a virtual antenna aperture up to $60\,\text{cm}\times 45\,\text{cm}$. Timestamp-interpolated robot poses and raw radar streams are fused via back-projection to reconstruct complex-valued 3D reflection volumes. For synthetic data generation, an open-source simulator takes arbitrary 3D triangular CAD meshes, extracts visible vertices, and models specular reflections and sharp edge diffractions before linearly blending them according to material properties. Downstream tasks apply multi-frequency energy thresholding to prompt SAM for occluded mask extraction, and train a convolutional network on blended simulations for zero-shot Sim2Real shape classification.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["3D Objects and Occluders<br/>76 YCB Objects / Cardboard and Fabric"] --> B["Robot Synthetic Aperture Acquisition<br/>UR5e Scanning + Dual-Band 24GHz/77GHz"]
    B --> C["3D Complex SAR Image Reconstruction<br/>Spatio-Temporal Interpolation + Back-Projection"]
    D["3D Object CAD Meshes<br/>YCB Triangular Meshes"] --> E["Hybrid Specular and Edge Simulation<br/>Normal-Gated Specular + Sharp Edge Diffraction"]
    C --> F["Multi-Spectral Energy-Guided SAM Segmentation<br/>24GHz Penetration Filter + 77GHz High-Res Prompt"]
    E --> G["Material-Augmented Sim2Real Shape Classification<br/>Randomized Weight Augmentation + CNN Classifier"]
    F --> H["NLOS Segmentation Masks and Class Labels"]
    G --> H
```

### Key Designs

**1. Robot Synthetic Aperture Acquisition: Dual-Band Scanning for Resolution and Penetration**

To overcome the severe angular resolution bottleneck of low-cost commercial mmWave arrays, the system sweeps an end-effector-mounted radar suite across a planar raster trajectory using a UR5e 6-DOF industrial arm, synthesizing an effective aperture between $55\,\text{cm}\times 22\,\text{cm}$ and $60\,\text{cm}\times 45\,\text{cm}$. Depth resolution $\delta_z$ is governed by radar bandwidth $B$ as $\delta_z = \frac{c}{2B}$, whereas cross-range horizontal and vertical resolutions depend on wavelength $\lambda$ and synthesized aperture span $D$ as $\delta_x = \frac{\lambda z_0}{2 D_x}$. The synthetic aperture reduces mmWave blur from tens of centimeters down to centimeter-scale object profiles.

To resolve the trade-off between penetration loss and spatial resolution, MITO integrates two complementary frequency bands: 77 GHz (TI IWR1443BOOST + DCA1000EVM, 4 GHz sweep bandwidth, $\lambda \approx 3.9\,\text{mm}$) and 24 GHz (Infineon Position2Go, $\lambda \approx 12.5\,\text{mm}$). The 77 GHz band delivers fine structural resolution but incurs substantial attenuation and phase distortion through dense cardboard and multi-layer fabric. Conversely, the 24 GHz band penetrates dense occluders with minimal attenuation, maintaining robust object-level reflection signatures. Time-synchronized radar samples and robot end-effector positions are integrated via back-projection to yield a 3D complex reflectivity field:

$$I(x,y,z)=\sum_{k=1}^{K}\sum_{j=1}^{N}S_{j,k}e^{\frac{j2\pi d(x,y,z,k)}{\lambda_{j}}}$$

where $K$ denotes the number of virtual antenna measurement locations, $N$ is the number of frequency samples, $S_{j,k}$ is the complex return sample, and $d(x,y,z,k)=2\|(x,y,z)-p_k\|$ is the round-trip distance between antenna location $p_k$ and voxel $(x,y,z)$.

**2. Hybrid Specular and Edge Simulation: Lightweight Multi-Physics Rendering for Arbitrary 3D Meshes**

To bypass computationally prohibitive full-wave numerical electromagnetic solvers, MITO introduces a lightweight ray-optical simulation engine compatible with arbitrary 3D triangular meshes. The simulator first performs ray-casting visibility checks to identify the visible vertex set $V$. Because mmWave wavelengths are comparable to macro-surface variations, diffuse scattering is minimal, leaving specular reflections and edge diffractions as the primary scattering modes.

The engine decouples physical scattering into two parallel pathways. The specular branch filters visible vertices whose surface normal $\boldsymbol{n}$ forms an angle with the sensor line-of-sight $(l-v)$ smaller than a threshold $\tau$; vertices directed away from the radar are set to zero amplitude. The edge diffraction branch detects sharp geometric discontinuities where adjacent face angles exceed threshold $\tau_e$, isolating an edge vertex set $V_e$. Individual simulated returns are integrated over synthetic radar trajectories and combined using convex weighting parameters to simulate diverse material properties:

$$I_{syn}(\alpha_1,\alpha_2)=\frac{\alpha_1}{\alpha_1+\alpha_2}I_s+\frac{\alpha_2}{\alpha_1+\alpha_2}I_e$$

where $I_s$ and $I_e$ denote the reconstructed voxel fields from specular and edge paths, and $\alpha_1, \alpha_2$ control the relative contribution of metallic specular glints versus dielectric boundary diffractions.

**3. Multi-Spectral Energy-Guided SAM Segmentation: RF Physics-Informed Zero-Shot Prompting**

Adapting the Segment Anything Model (SAM) to 3D complex-valued radar volumes requires converting single-channel volumetric intensity into optical prompt representations while filtering occluder artifacts. The pipeline collapses 3D magnitude voxels along the depth axis into a 2D intensity map and colorizes it using a rainbow colormap.

Rather than relying on noisy single-band peak detection—which frequently triggers false positives on cardboard surfaces at 77 GHz—MITO implements a dual-band intersection prompting mechanism. Candidate 2D points are retained as positive prompts only if their reflection power simultaneously exceeds adaptive thresholds in both the 24 GHz and 77 GHz projection maps. The 24 GHz map acts as a spatial penetration filter that rejects cardboard surface scattering, while the 77 GHz map provides sharp localization. The filtered prompts and colorized 77 GHz image are fed directly into SAM without weight fine-tuning to segment occluded objects.

**4. Material-Augmented Sim2Real Shape Classification: Synthetic-Trained Robust Geometry Recognition**

In NLOS scenarios, visual texture and color are entirely inaccessible, leaving 3D electromagnetic scattering geometry as the sole discriminative cue. Precisely estimating complex dielectric constants for dozens of everyday items is impractical for scalable deployment. MITO adopts an end-to-end Sim2Real strategy using a convolutional neural network comprising 5 convolutional layers, 3 fully connected layers, and a softmax head.

To bridge the domain gap between idealized CAD simulation and real-world radar speckle, the training pipeline applies a randomized material augmentation scheme. During each training epoch, blending coefficients are sampled randomly as $(\alpha_1, \alpha_2) \sim \mathcal{U}(0, 1)$, dynamically generating diverse reflection maps for each object. Combined with spatial rotations, translations, random voxel masking, and Gaussian blur, the network learns material-invariant geometric representations on purely synthetic CAD data, generalizing directly to real-world LOS and NLOS radar scans.

### A Worked Example
Consider imaging a metal wrench sealed inside a closed cardboard box:
1. The UR5e arm moves the dual-band radar platform across a $60\times 45\,\text{cm}$ grid, recording raw complex I/Q time-series frames.
2. Back-projection reconstructs a 3D complex reflection volume, which is depth-projected into 2D magnitude maps.
3. The 24 GHz signal penetrates the cardboard box with negligible power loss, identifying the spatial presence of the wrench while ignoring box boundaries; the 77 GHz signal produces high-frequency diffractions along the wrench's metallic jaws and handle.
4. Co-thresholding selects 5 prompt coordinates located along the wrench's structural spine and jaws, feeding them into SAM to generate a clean 2D object mask.
5. The masked radar patch is forwarded to the 5-layer CNN trained purely on synthetic CAD meshes, which outputs the correct "wrench" category with over 88% confidence.

### Loss & Training
The classification network is supervised on synthetic data using categorical cross-entropy loss:

$$\mathcal{L}_{CE} = -\sum_{c=1}^{C} y_c \log \hat{y}_c$$

where $C=76$ classes from the YCB benchmark. Optimization uses Adam with a learning rate of $10^{-4}$ and batch size 32. For simulation accuracy benchmarking, real and synthetic point clouds $P_R, P_S$ are extracted via intensity threshold $\tau_P$ and aligned using Iterative Closest Point (ICP). Geometric fidelity is quantified by the 3D F-Score at distance threshold $\tau_F$:

$$PR = \frac{1}{N_R}\sum_{i=1}^{N_R}\mathbb{I}_{d(P_R(i),P_S)<\tau_F},\quad RE = \frac{1}{N_S}\sum_{j=1}^{N_S}\mathbb{I}_{d(P_S(j),P_R)<\tau_F},\quad F = \frac{2\cdot PR\cdot RE}{PR + RE}$$

## Key Experimental Results

### Main Results
The performance of zero-shot SAM segmentation across 76 everyday YCB objects in both Line-of-Sight (LOS) and Non-Line-of-Sight (NLOS, occluded by cardboard and fabric) conditions is summarized below:

| Modality / Condition | Precision (Pre.) | Recall | F1-Score | IoU | Accuracy (Acc.) |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Line-of-Sight (LOS)** | | | | | |
| RGB-D Camera | 99.7% | 99.5% | 99.4% | 98.9% | 99.9% |
| 24 GHz Radar | 57.9% | 50.1% | 37.3% | 22.9% | 93.7% |
| 77 GHz Radar | 98.2% | 56.4% | 71.4% | 55.5% | 97.9% |
| Multi-Spectral (24 + 77 GHz) | 97.1% | 62.6% | 74.4% | 59.3% | 98.0% |
| **Non-Line-of-Sight (NLOS)** | | | | | |
| RGB-D Camera | 3.6% | 100%* | 7.0% | 3.6% | 14.0% |
| 24 GHz Radar | 53.0% | 38.7% | 29.1% | 17.0% | 92.1% |
| 77 GHz Radar | 95.4% | 57.7% | 70.2% | 54.1% | 97.7% |
| Multi-Spectral (24 + 77 GHz) | 95.1% | 63.1% | 70.8% | 54.9% | 97.6% |

*Note: In NLOS conditions, the camera nominally achieves 100% recall because prompts land on the cardboard surface, prompting SAM to segment the entire box container. This yields an unusable 3.6% precision, highlighting the total breakdown of optical sensors.

### Ablation Study

**1. 3D F-Score Accuracy of the Physical Simulator Across Reflection Modes**
Evaluating geometric agreement between real-world captured point clouds and simulated point clouds across different reflection modeling methods:

| Simulation Method | 25th Percentile | 50th Percentile (Median) | 75th Percentile | Note |
|:---|:---:|:---:|:---:|:---|
| Edge Only ($\alpha_1=0, \alpha_2=1$) | 49% | 71% | 88% | Misses specular reflections on flat facets |
| Specular Only ($\alpha_1=1, \alpha_2=0$) | 68% | 90% | 97% | Omits sharp contour and corner diffractions |
| **MITO Combined Simulation** | **85%** | **94%** | **98%** | **Median improves by 4%; 25th percentile jumps by 17%** |

**2. Impact of Simulated Training Data on Sim2Real Shape Classification Accuracy**
Evaluating classification accuracy on real-world test images when training the 5-layer CNN on different simulation configurations:

| Edge Branch | Specular Branch | LOS Accuracy | NLOS Accuracy | Overall Accuracy |
|:---:|:---:|:---:|:---:|:---:|
| ✓ | ✗ | 61.1% | 75.0% | 67.6% |
| ✗ | ✓ | 77.7% | 75.0% | 76.4% |
| **✓** | **✓** | **88.8%** | **81.2%** | **85.2%** |

### Key Findings
- **High NLOS Stability**: Multi-spectral radar achieves an F1-Score of 70.8% in NLOS compared to 74.4% in LOS—a drop of only 3.6%—whereas optical cameras collapse from 99.4% down to 7.0%.
- **Cross-Frequency Complementarity**: 77 GHz provides sharp structural detail while 24 GHz filters out cardboard clutter; fusing both modalities increases NLOS segmentation recall from 57.7% to 63.1%.
- **Necessity of Dual-Reflection Modeling**: Classifiers trained solely on edge or specular simulations reach only 67.6% and 76.4% overall real-world accuracy, whereas the hybrid multi-physics model achieves 85.2%, demonstrating the value of modeling both scattering phenomena.

## Highlights & Insights
- **Hardware-Algorithm Co-Design**: By mobilizing a compact radar sensor using a robotic arm to construct a sub-meter synthetic aperture, the system sidesteps the massive footprint and prohibitive cost of physical millimeter-wave phased arrays.
- **Physics-Informed Foundation Model Prompting**: Instead of retraining large vision models like SAM on radar imagery, the method translates dual-frequency radio wave propagation physics into reliable prompt coordinates.
- **Efficient Sim2Real Formulation**: Rather than computing computationally heavy full-wave electromagnetic solutions, decomposing returns into normal-thresholded specular reflections and dihedral edge diffractions provides a fast, accurate simulator capable of direct transfer to real objects.

## Limitations & Future Work
- **Specular Dropouts and Recall Ceiling**: Due to specular scattering, surface normals not oriented toward the radar reflect energy away, leading to missing point cloud regions and capping segmentation recall around 63%. Future work should integrate 3D neural shape completion priors.
- **Scanning Latency in Dynamic Settings**: Raster-scanning with an industrial arm takes tens of seconds per object, restricting current capabilities to static scenes. Sparse trajectory reconstruction and compact MIMO hardware are needed for dynamic environments.
- **Beyond 2D Masks to 6-DoF Pose**: The benchmark is currently limited to segmentation and categorical classification; extending pipeline outputs to 6-DoF pose estimation will be vital for robotic grasping in occluded containers.

## Related Work & Insights
- **vs. mmWave Autonomous Driving and Body Datasets (nuScenes, K-Radar, mmBody)**: Prior datasets focus on long-range vehicular targets or coarse human skeletal tracking. MITO focuses on desktop manipulation objects (YCB) with dense, centimeter-scale SAR geometry.
- **vs. TSA Concealed Weapon Scanners**: Security imaging datasets focus strictly on metallic guns and knives. MITO spans 76 everyday objects composed of plastics, wood, glass, and composite dielectrics.
- **vs. Optical/Laser NLOS Imaging**: Time-resolved laser systems (SPADs) rely on multi-bounce diffuse reflections around corners but cannot penetrate sealed cardboard boxes. Millimeter-wave radar directly transmits through opaque media.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first everyday-object mmWave NLOS perception benchmark with an open-source hybrid simulator.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Captures 24 million frames across 76 objects, with comprehensive dual-frequency comparisons and verified Sim2Real transfer.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous treatment of radar signal processing, clean problem formulation, and clearly structured experimental findings.
- Value: ⭐⭐⭐⭐⭐ Offers a transformative cross-modal foundation for non-line-of-sight robotic manipulation and warehouse inventory inspection.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2024\] Domain Reduction Strategy for Non-Line-of-Sight Imaging](../../ECCV2024/others/domain_reduction_strategy_for_non-line-of-sight_imaging.md)
- [\[NeurIPS 2026\] Runtime Monitoring of Perception-Based Autonomous Systems via Embedding Temporal Logic](https://en.papernotes.org/NeurIPS2026/robotics/runtime_monitoring_of_perception-based_autonomous_systems_via_embedding_temporal/)
- [\[NeurIPS 2026\] Neural Field Thermal Tomography: A Differentiable Physics Framework for Non-Destructive Testing](https://en.papernotes.org/NeurIPS2026/others/neural_field_thermal_tomography_a_differentiable_physics_framework_for_non_/)
- [\[NeurIPS 2026\] Natural Jammers: When Non-Robust Features Become Antagonistic](https://en.papernotes.org/NeurIPS2026/interpretability/natural_jammers_when_non_robust_features_become_antagonistic/)
- [\[NeurIPS 2026\] Computing All Optimal Partial $p$-Wasserstein Matchings on the Line](https://en.papernotes.org/NeurIPS2026/others/computing_all_optimal_partial_p-wasserstein_matchings_on_the_line/)

</div>

<!-- RELATED:END -->

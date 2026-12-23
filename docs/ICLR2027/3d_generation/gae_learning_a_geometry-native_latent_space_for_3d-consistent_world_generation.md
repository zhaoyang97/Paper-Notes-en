---
title: >-
  [Paper Note] GAE: Learning a Geometry-Native Latent Space for 3D-Consistent World Generation
description: >-
  [ICLR 2027][3D Generation & Editing][Geometry-Native Latent Space] GAE reparameterizes a frozen geometry foundation model's four-level feature hierarchy into a compact 64/128-channel latent jointly decodable to RGB and 3D geometry, cutting FVD by 12.7%/23.1% and halving camera ATE on RealEstate10K under matched flow models.
tags:
  - ICLR 2027
  - 3D Generation & Editing
  - Geometry-Native Latent Space
  - 3D-Consistent World Generation
  - Flow Matching
  - Autoencoder
date: 2026-12-19
content_hash: 77ac8b183bc4f4fe
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/3d_generation/gae_learning_a_geometry-native_latent_space_for_3d-consistent_world_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/3d_generation/gae_learning_a_geometry-native_latent_space_for_3d-consistent_world_generation/) for clean math rendering, diagrams, and cross-venue search.

# GAE: Learning a Geometry-Native Latent Space for 3D-Consistent World Generation

**Conference**: ICLR 2027  
**arXiv**: [2609.24981](https://arxiv.org/abs/2609.24981)  
**OpenReview**: [https://openreview.net/forum?id=jDSV8YrtWR](https://openreview.net/forum?id=jDSV8YrtWR)  
**Area**: 3D Generation & Editing  
**Keywords**: geometry-native latent space, 3D-consistent world generation, flow matching, autoencoder, multi-view generation  
**Web**: [https://en.papernotes.org/ICLR2027/3d_generation/gae_learning_a_geometry-native_latent_space_for_3d-consistent_world_generation/](https://en.papernotes.org/ICLR2027/3d_generation/gae_learning_a_geometry-native_latent_space_for_3d-consistent_world_generation/)  

## TL;DR
GAE compresses the four-level feature hierarchy of a frozen geometry foundation model (DA3) into a compact 64/128-channel geometry-native latent that jointly decodes to RGB and 3D geometry; under a matched conditional flow generator, it lowers FVD by 12.7% on RealEstate10K and 23.1% on DL3DV while roughly halving camera-trajectory error on RealEstate10K.

## Background & Motivation
Modern video and multi-view generators can synthesize photorealistic frames yet still suffer from geometric drift and camera-trajectory deviations when moving through a scene, whereas geometry foundation models such as DUSt3R, VGGT, and Depth Anything 3 (DA3) reliably recover coherent depth, camera poses, and point maps in a shared 3D frame from just a handful of real images. The authors frame this gap between what perception can read and what generation can write as a representation bottleneck rather than purely a generator-capacity issue. Pixel VAEs (e.g., SD-VAE, WAN2.1 VAE) organize information around appearance reconstruction, while semantic representation autoencoders (e.g., RAEv2) structure high-level semantics; neither makes depth, camera rays, and cross-view correspondences natively readable in the evolving state. Most existing remedies—camera-pose conditioning, auxiliary feature alignment, joint RGB-depth heads, or geometric reward post-training—still bolt geometry onto an appearance-led latent space.

Directly using raw geometry-backbone features as the generative state runs into a different structural mismatch. In DA3, the geometry head (DPT) consumes a four-level feature hierarchy rather than a single tensor: modeling all levels jointly requires a cascade of coupled high-dimensional generators (as in GLD), whereas picking a single level forces an unfavorable trade-off—shallow level L0 preserves local detail and cross-view correspondence but resists smooth generative transport, while deep level L3 is smoother yet loses substantial spatial and cross-view structure. Worse still, individual raw DA3 levels are severely redundant and ill-conditioned: despite having 3,072 channels, each level spans an effective rank of only ~11 with covariance condition numbers between $10^8$ and $10^{16}$, concentrating useful variance along a tiny, wildly scaled subspace.

Because geometric structure is already encoded inside perception backbones, the missing piece is a generative reparameterization that preserves it while making it tractable for flow matching. **Core idea: train a compact Geometry-Native Autoencoder (GAE) between DA3's frozen encoder and frozen DPT geometry head to compress the full four-level hierarchy into a single 64/128-channel latent jointly decodable to RGB and 3D geometry, shaped by C-RADIO token alignment and DINOv2 pairwise structural supervision so that one standard conditional flow model can evolve a 3D-consistent world state.**

## Method

### Overall Architecture
GAE embeds the 3D inductive bias directly into the generated latent state through a two-stage training pipeline. In Stage 1, the DA3 encoder and original DPT geometry head stay frozen while a learned feature codec and a separate RGB head compress the four-level geometry hierarchy into a compact spatial grid and shape it with dual-teacher representation losses. In Stage 2, the entire codec is frozen and a DDT-style conditional flow-matching transformer operates over standardized posterior-mean latents, conditioned on clean reference tokens, metric Plücker rays, and text prompts to jointly synthesize all target-view latents that decode natively into RGB, depth, camera rays, and 3D point maps.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-View Input Images<br/>Frozen DA3 encoder extracts 4 levels"] --> B["Hierarchy Fusion & Compact Codec<br/>Per-level norm + fuse → 64/128 ch"]
    B --> C["Dual-Teacher Latent Shaping<br/>C-RADIO token align + DINOv2 pairs"]
    C --> D["Frozen Geometry & RGB Joint Decoding<br/>Rebuild 4 levels → frozen DPT + RGB head"]
    D -->|Freeze codec & standardize posterior mean| E["Inference-Aligned Conditional Flow<br/>Clean ref tokens + metric rays + text"]
    E --> F["Joint Outputs<br/>Multi-view RGB + depth / cameras / points"]
```

### Key Designs

**1. Hierarchy Fusion & Compact Codec: compressing an ill-conditioned 3,072-channel hierarchy into 64/128 channels**

Raw DA3 levels are too wide and spectrally skewed for direct generative transport, with 3,072 channels per level, effective rank ~11, and condition numbers from $10^8$ to $10^{16}$. GAE first normalizes each level's patch tokens using fixed per-channel training statistics so high-variance channels do not dominate, reshapes the four levels back onto their spatial patch grids, and concatenates them along the channel axis into a single fused tensor.

A lightweight convolutional-pyramid encoder and decoder augmented with spatial self-attention then compress this fused tensor strictly along the channel dimension—preserving the native DA3 patch grid ($18 \times 18$ at $252 \times 252$ resolution)—down to $C_z \in \{64, 128\}$ channels and reconstruct all four feature levels in one pass. A small KL penalty regularizes the bottleneck during codec training without pushing it into an over-smoothed VAE regime, while flow training and inference deterministically use the channel-standardized posterior mean. This reparameterization drops the covariance condition number from above $10^8$ down to 53.1 (GAE-64) and 227 (GAE-128) while lifting effective rank to 37–51.

**2. Dual-Teacher Latent Shaping: balancing smooth flow transport with spatial and cross-view structure**

Reconstruction losses dictate what information survives compression, but not how that information is arranged for flow matching: a reconstruction-only codec remains compact and well-conditioned yet still exhibits high single-view transport complexity ($\rho = 0.820$) and weak semantic neighborhoods (LNC@5 = 0.310). Unlike REPA, which supervises intermediate denoiser layers during generative training, GAE shapes the codec's posterior mean directly in Stage 1 using two frozen vision teachers that are discarded afterward.

First, a token-wise cosine alignment loss $\mathcal{L}_{\mathrm{tok}}$ maps each posterior token through a lightweight projector $g_\eta$ to match co-located C-RADIO features, sharply lowering transport complexity ($\rho$: $0.820 \to 0.700$) and raising LNC@5 to 0.490. However, the authors' diagnostics reveal a hidden side effect: aligning locations independently collapses pairwise spatial geometry, causing local distance structure (LDS) to plunge from 0.240 to 0.020 and spatial relative similarity (SRSS) from 0.300 to 0.030. To restore relational structure directly in the raw posterior space without requiring channel-dimension matching, GAE adds a pairwise similarity loss $\mathcal{L}_{\mathrm{struct}}$ against a frozen DINOv2 teacher:

$$\mathcal{L}_{\mathrm{struct}} = \frac{1}{VN(N-1)}\sum_{v}\sum_{i\neq j}\left(\left\langle\hat{\bm{\mu}}_{v,i},\hat{\bm{\mu}}_{v,j}\right\rangle - \left\langle\hat{\mathbf{d}}_{v,i},\hat{\mathbf{d}}_{v,j}\right\rangle\right)^{2}$$

Combining both terms as $\mathcal{L}_{\mathrm{repr}} = \lambda_{\mathrm{repa}}(\mathcal{L}_{\mathrm{tok}} + \lambda_\mu \mathcal{L}_{\mathrm{struct}})$ with $\lambda_{\mathrm{repa}}=0.25$ and $\lambda_\mu=8.0$ keeps low transport complexity ($\rho = 0.674$) while recovering LDS to 0.444, SRSS to 0.553, and multi-view effective rank from 26.0 to 45.2.

**3. Frozen Geometry & RGB Joint Decoding: locking native geometric readability via a frozen DPT head**

Unfreezing the geometry head during codec training would let it adapt around information dropped by the bottleneck, eroding the latent's true geometry-native property; conversely, preserving geometry features alone does not guarantee crisp RGB rendering. GAE therefore pairs two readouts on the same compact latent: the feature decoder reconstructs all four DA3 levels and feeds them into the completely frozen original DPT head to decode depth, camera rays, and derived point maps (supervised against pseudo-targets produced by the same frozen DPT head on real features), while a separate learned RGB head renders appearance directly from $\mathbf{z}_v$.

Forcing both readouts to succeed from one compact bottleneck ensures that appearance and multi-level 3D geometry coexist in a unified state. Moreover, because GAE reconstructs the full four-level hierarchy in a single forward pass, inference requires no backbone re-propagation from a generated shallow layer—eliminating the missing non-spatial special-token (CLS/camera token) issue that degrades raw single-layer L0 geometry readouts.

**4. Inference-Aligned Conditional Flow: removing set-encoding mismatch and unifying multimodal control**

Geometry foundation encoders are set-conditioned: encoding a reference image jointly with target views yields different features than encoding that reference alone. Placing full-set reference latents inside the evolving ODE state during training therefore creates a train–test distribution mismatch because target views are unavailable at inference. GAE enforces strict inference alignment by jointly encoding only the $K$ observed reference views into clean conditioning tokens $\bar{\mathbf{z}}^{\mathrm{ref}}$, tagging them with timestep $t=0$, and prepending them to all $V$ noisy output slots (including any output slot at a reference camera pose). Reference tokens participate in full self-attention at every layer but are stripped before the prediction head, allowing every output view to evolve cleanly under a single standard Euler sampler without clamping.

For camera and semantic control, each latent grid cell receives a world-space Plücker ray $(\mathbf{d}, \mathbf{m})$ decomposed into ray direction $\mathbf{d}$, normalized moment $\hat{\mathbf{m}}$, and log-magnitude $s = \log(\|\mathbf{m}\| + \epsilon)$ to preserve metric translation scale. Following SCoPE, these ray embeddings modulate query/key self-attention so pairwise token interactions depend directly on metric camera geometry, while frozen Qwen3-0.6B text features enter via cross-attention. Independent condition dropout across text, cameras, and references allows one set of flow weights to handle text-to-image+depth, camera-controlled video generation, and reference-conditioned novel-view synthesis.

### Loss & Training
Stage 1 jointly trains the feature codec and RGB decoder on mixed single- and multi-view data under $\mathcal{L}_{\mathrm{codec}} = \mathcal{L}_{\mathrm{feat}} + \lambda_{\mathrm{kl}}\mathcal{L}_{\mathrm{kl}} + \mathcal{L}_{\mathrm{rgb}} + \mathcal{L}_{\mathrm{geo}} + \mathcal{L}_{\mathrm{repr}}$, where $\mathcal{L}_{\mathrm{feat}}$ is a weighted per-level feature reconstruction loss, $\mathcal{L}_{\mathrm{rgb}}$ combines pixel and perceptual terms, and $\mathcal{L}_{\mathrm{geo}}$ supervises depth and ray outputs against frozen DA3 pseudo-targets.

Stage 2 freezes the codec and trains a conditional flow transformer along the linear path $\bar{\mathbf{z}}_t = (1-t)\bar{\mathbf{z}}^{\mathrm{gt}} + t\bm{\epsilon}$. Following RAEv2, the network predicts the clean latent $\hat{\bar{\mathbf{z}}}^{\mathrm{gt}}$, converts it to velocity via $\hat{\mathbf{u}}_t = (\bar{\mathbf{z}}_t - \hat{\bar{\mathbf{z}}}^{\mathrm{gt}})/\max(t, 0.05)$, and minimizes weighted velocity MSE. All controlled comparisons use an identical ~0.93B-parameter DDT transformer (28 encoder blocks of width 768 and 6 decoder blocks of width 2048), trained on an equal mixture of RealEstate10K and DL3DV nine-view $252 \times 252$ clips across 8 GPUs in BF16 with AdamW (cosine decay to $10^{-6}$ over 100k steps, EMA 0.9995), interleaving one single-view T2I batch every three multi-view updates and dropping text/camera/reference with probabilities 0.10/0.05/0.05; sampling uses 50 Euler steps and CFG=2. A separate final model for qualitative showcases scales to 81 views at $672 \times 378$ across multi-domain datasets on 80 GPUs for 60k steps.

## Key Experimental Results

### Main Results
All controlled latent families share the same 0.93B flow backbone, training budget, and sampling protocol, evaluated on shared held-out pools of 64 scenes each from RealEstate10K and DL3DV (9 views at $252 \times 252$, 1 reference view). GLD and Gen3R are external full pipelines reported as references outside the controlled ranking. 3D consistency is evaluated by running VGGT (independent of all latent backbones) on generated and real clips to compute Sim(3)-aligned camera trajectory errors alongside MEt3R.

| Latent / Method | RE10K FVD↓ | RE10K PSNR↑ | RE10K VGGT ATE↓ | RE10K MEt3R↓ | DL3DV FVD↓ | DL3DV PSNR↑ | DL3DV VGGT ATE↓ | DL3DV MEt3R↓ |
|---|---|---|---|---|---|---|---|---|
| SD-VAE (single-image VAE) | 258.6 | 19.32 | 0.0072 | 0.1385 | 373.2 | 17.05 | 0.0073 | 0.1542 |
| WAN2.1 VAE (video VAE) | 362.9 | 16.52 | 0.0225 | 0.1441 | 596.7 | 14.31 | 0.0243 | 0.1777 |
| RAEV2 (semantic RAE) | 379.4 | 17.60 | 0.0085 | 0.1263 | 453.4 | 16.01 | 0.0104 | 0.1549 |
| DA3-GIANT L0 (raw geometry) | 298.6 | 18.31 | 0.0085 | 0.1420 | 376.5 | 16.68 | 0.0110 | 0.1721 |
| DA3-GIANT L3 (raw geometry) | 488.9 | 16.82 | 0.0112 | 0.1575 | 584.8 | 16.22 | 0.0097 | 0.1754 |
| **GAE-128 (Ours)** | 233.4 | 19.54 | 0.0041 | 0.1213 | 345.2 | 17.39 | **0.0056** | **0.1347** |
| **GAE-64 (Ours)** | **225.7** | **20.02** | **0.0034** | **0.1208** | **287.0** | **18.00** | **0.0056** | 0.1370 |
| *GLD (external ref.)* | *446.3* | *14.85* | *0.0166* | *0.1572* | *591.8* | *14.43* | *0.0125* | *0.2127* |
| *Gen3R (external ref.)* | *266.4* | *17.73* | *0.0079* | *0.1145* | *365.4* | *16.16* | *0.0096* | *0.1456* |

Native geometry decoded directly from sampled latents is compared below against Pi3 predictions on the real target frames (depth and point maps) and ground-truth dataset camera trajectories:

| Method | RE10K AbsRel↓ | RE10K $\delta_1$↑ | RE10K Chamfer↓ | RE10K ATE↓ | DL3DV AbsRel↓ | DL3DV $\delta_1$↑ | DL3DV Chamfer↓ | DL3DV ATE↓ |
|---|---|---|---|---|---|---|---|---|
| DA3-GIANT L0 (controlled) | 0.157 | 0.822 | 0.540 | 0.019 | 0.245 | 0.715 | 0.330 | 0.019 |
| **GAE-128 (Ours)** | 0.139 | 0.849 | **0.432** | 0.013 | 0.225 | 0.750 | 0.325 | 0.016 |
| **GAE-64 (Ours)** | **0.134** | **0.857** | 0.501 | **0.010** | **0.204** | **0.765** | **0.262** | **0.014** |
| *GLD (external ref.)* | *0.259* | *0.696* | *0.944* | *0.037* | *0.318* | *0.598* | *0.487* | *0.027* |
| *Gen3R (external ref.)* | *0.169* | *0.792* | *0.712* | *0.035* | *0.221* | *0.687* | *0.570* | *0.032* |

### Ablation Study
Ablations on RealEstate10K isolate backbone capacity, representation shaping, reference conditioning, pose scale, and text-to-image co-training (Diag. reports VGGT ATE, reference–target point-cloud gap, scale-sensitive SE(3) ATE without Sim(3), and LPIPS across the four blocks respectively):

| Config (RealEstate10K) | FVD↓ | PSNR↑ | MEt3R↓ | Diag.↓ | Note |
|---|---|---|---|---|---|
| LARGE-128 + $\mathcal{L}_{\mathrm{repr}}$ | 270.5 | 19.12 | 0.1192 | 0.0048 | weaker geometry backbone hurts FVD and ATE |
| GIANT-128, no $\mathcal{L}_{\mathrm{repr}}$ | 266.4 | 19.19 | 0.1226 | 0.0044 | reconstruction-only latent lags in flow quality |
| GIANT-128 + $\mathcal{L}_{\mathrm{tok}}$ | 241.9 | 19.40 | 0.1212 | 0.0042 | token alignment improves FVD but breaks spatial pairs |
| GIANT-128 + $\mathcal{L}_{\mathrm{tok}} + \mathcal{L}_{\mathrm{struct}}$ | 233.4 | 19.54 | 0.1213 | 0.0041 | full dual-teacher shaping boosts appearance & pose |
| Reference latent in ODE state | 257.1 | 18.91 | 0.1217 | 0.1016 | set-encoding mismatch; >3× larger ref–tgt PC gap |
| Clean conditioning token (GAE-64) | **225.7** | **20.02** | **0.1208** | **0.0318** | eliminates train–test mismatch across all metrics |
| Per-scene normalized pose | 350.7 | 16.28 | 0.1290 | 0.0346 | losing metric scale worsens SE(3) ATE nearly 4× |
| Metric pose | **225.7** | **20.02** | **0.1208** | **0.0093** | physical scale yields large consistency & visual gains |
| Without T2I co-training | 472.9 | 16.77 | 0.1262 | 0.199 | severe drop in perceptual quality; FVD more than doubles |
| With T2I co-training | **225.7** | **20.02** | **0.1208** | **0.143** | substantial boost to visual fidelity and generalization |

### Key Findings
- **The more compact GAE-64 outperforms GAE-128 in downstream generation**: While GAE-128 edges out GAE-64 on standalone RGB reconstruction (ImageNet PSNR 28.76 vs. 27.30; multi-view rFVD 4.3 vs. 9.1), GAE-64 achieves lower transport complexity $\rho$ (0.634 vs. 0.674), tighter spectral conditioning $\kappa$ (53.1 vs. 227), and stronger spatial structure (LDS 0.631 vs. 0.444). Consequently, GAE-64 dominates flow generation—reducing FVD by 12.7% on RealEstate10K and 23.1% on DL3DV over the strongest non-GAE controlled latent while cutting independent VGGT ATE by 52.8% and 23.3%.
- **Dual-teacher shaping resolves the transport-vs-structure trade-off**: Adding C-RADIO token alignment alone reduces $\rho$ from 0.820 to 0.700 but collapses LDS from 0.240 to 0.020; adding DINOv2 pairwise similarity supervision restores LDS to 0.444 and pushes FVD further down from 266.4 to 241.9 and 233.4, confirming that relational geometry directly aids multi-view synthesis.
- **Inference-aligned conditioning, metric scale, and T2I co-training deliver major gains**: Separating clean reference tokens from the ODE state shrinks the reference–target point-cloud gap by more than 3× (0.1016 → 0.0318), metric Plücker rays cut scale-sensitive SE(3) ATE nearly 4× (0.0346 → 0.0093), and interleaving T2I batches halves FVD (472.9 → 225.7).

## Highlights & Insights
- **Freezing both ends of the geometry backbone locks in true native readability**: Sandwiching the learned bottleneck between a frozen DA3 encoder and a frozen DPT head prevents the decoder from compensating for lost geometric cues while rebuilding the full four-level hierarchy in one pass—far cleaner than cascading diffusion models over 3,072-channel raw features.
- **Diagnostic-driven representation shaping**: Rather than tuning losses blindly, the authors first quantify two concrete pathologies—extreme spectral anisotropy in raw geometry features and pairwise-structure collapse under point-wise alignment—then fix them systematically with C-RADIO and DINOv2. The diagnostic suite ($\rho, \kappa, \text{effrank}, \text{LDS}, \text{SRSS}, \text{xLNC}^*$) transfers directly to vetting other multimodal or embodied autoencoders.
- **Clean separation of set-encoded evidence from ODE variables**: Identifying and eliminating the set-conditioning train–test mismatch via $t=0$ reference tokens keeps a single standard Euler sampler valid across both conditioned and unconditional regimes, a practical blueprint for any world model built atop multi-view perception encoders.

## Limitations & Future Work
- **Bounded by frozen DA3 pseudo-targets and static-scene evaluation**: Stage 1 geometry supervision relies on frozen DA3 outputs rather than ground-truth 3D scans, capping geometric fidelity at the backbone's ceiling. Controlled quantitative benchmarks are also limited to static scenes (RealEstate10K and DL3DV), leaving non-rigid motion and dynamic 4D world generation quantitatively unverified.
- **Long-horizon and high-resolution results remain qualitative**: All controlled numbers are measured on 9 views at $252 \times 252$. The 81-view $672 \times 378$ rollouts and text-conditioned RGB+depth generations are qualitative showcases whose point clouds simply concatenate unprojected per-view depths without cross-view fusion or quantitative drift benchmarks.
- **No native temporal compression**: GAE compresses only along channels while keeping the full per-frame spatial patch grid. Although this simplifies exact per-frame camera control, token counts scale linearly with sequence length, motivating future spatiotemporal geometry-native compression for minute-scale world rollouts.

## Related Work & Insights
- **vs GLD (Jang et al., 2026)**: GLD cascades flow models across raw DA3/VGGT hierarchy levels and propagates through the backbone to recover remaining features; GAE compresses the full hierarchy into a single 64/128-channel Euclidean latent modeled by one flow network, substantially outperforming GLD in both FVD and 3D geometry accuracy.
- **vs Gen3R (Huang et al., 2026)**: Gen3R couples appearance generation with a separate dedicated geometry latent, attaining slightly lower MEt3R on RealEstate10K (0.1145 vs. 0.1208); GAE unifies RGB and geometry inside one compact shared state and achieves stronger FVD, native geometry metrics, and camera ATE on both RealEstate10K and DL3DV.
- **vs RAEv2 (Singh et al., 2026) and REPA (Yu et al., 2025a)**: RAEv2 models frozen semantic representations and REPA aligns intermediate denoiser features, neither offering native 3D geometry readout; GAE adapts representation-level shaping to the autoencoder stage of a geometry backbone, establishing a shared latent interface between perception and generation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reparameterizing a multi-level geometry backbone into a single compact, flow-friendly latent jointly decodable to RGB and 3D geometry targets a foundational bottleneck in world modeling.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous controlled comparison across seven latent families under an identical 0.93B flow protocol spanning diagnostics, reconstruction, RGB generation, independent 3D consistency, and native geometry; only held back by qualitative-only long-rollout and dynamic-scene coverage.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, transparent three-step shaping analysis, and candid reporting of subtle controls such as raw-L0 special-token initialization.
- Value: ⭐⭐⭐⭐⭐ Provides a clean, reproducible blueprint for unifying 3D perception and generative world models through a shared geometry-native latent space.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Procedura: Agentic 3D Modeling with Procedural Control](procedura_agentic_3d_modeling_with_procedural_control.md)
- [\[NeurIPS 2026\] MoCA: Mixture-of-Components Attention for Scalable Compositional 3D Generation](../../NeurIPS2026/3d_generation/moca_mixture-of-components_attention_for_scalable_compositional_3d_generation.md)
- [\[ICLR 2027\] CADBench: A Multimodal Benchmark for AI-Assisted CAD Program Generation](cadbench_a_multimodal_benchmark_for_ai-assisted_cad_program_generation.md)
- [\[NeurIPS 2026\] ELSA3D: Elastic Semantic Anchoring for Unified 3D Understanding and Generation](../../NeurIPS2026/3d_generation/elsa3d_elastic_semantic_anchoring_for_unified_3d_understanding_and_gen.md)
- [\[ICLR 2027\] WorldSculpt: Generating Compositional Worlds from Grounded Videos](worldsculpt_generating_compositional_worlds_from_grounded_videos.md)

</div>

<!-- RELATED:END -->

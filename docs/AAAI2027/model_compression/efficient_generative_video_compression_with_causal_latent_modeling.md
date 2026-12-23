---
title: >-
  [Paper Note] Efficient Generative Video Compression with Causal Latent Modeling
description: >-
  [AAAI 2027][Model Compression][Video Compression] CGVC preserves richer video latents and reuses causal context, reducing DISTS BD-Rate by 91.8% against DCVC-RT on UVG.
tags:
  - AAAI 2027
  - Model Compression
  - Video Compression
  - Entropy Coding
  - Temporal Cache
content_hash: 1e5d4aab2f202c00
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/model_compression/efficient_generative_video_compression_with_causal_latent_modeling/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/model_compression/efficient_generative_video_compression_with_causal_latent_modeling/) for clean math rendering, diagrams, and cross-venue search.

# Efficient Generative Video Compression with Causal Latent Modeling

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2612.05520](https://arxiv.org/abs/2612.05520)  
**Area**: Model Compression  
**Keywords**: video compression, causal video tokenizer, entropy coding, temporal cache, rate–perception trade-off  
**Web**: [https://en.papernotes.org/AAAI2027/model_compression/efficient_generative_video_compression_with_causal_latent_modeling/](https://en.papernotes.org/AAAI2027/model_compression/efficient_generative_video_compression_with_causal_latent_modeling/)  

## TL;DR

CGVC combines a causal video tokenizer with a wider latent bottleneck, a cross-group cache, and shared entropy coding for the first and later groups; it reduces DISTS BD-Rate by 91.8% against DCVC-RT on UVG and decodes the paper's nominal 720p input at 39.21 FPS on an RTX 5090.

## Background & Motivation

At very low bitrates, codecs optimized for pixel distortion cannot retain all the fine texture and tend to produce smooth reconstructions. Generative codecs can synthesize more natural-looking texture, but often move substantial computation to the decoder. A stronger generative prior does not necessarily improve fidelity: once a tokenizer discards cues about texture or contours, the decoder may synthesize plausible details that differ from the source. Reconstructions that look adequate frame by frame can also flicker when latent quantization perturbs adjacent groups differently.

Rather than scaling the decoder first, the paper separates three costs: how much information is lost on the way into latent space, how much a quantized group can reuse from the decoded past, and whether the lack of history for the first group warrants an entirely separate model. The first two determine how much detail is available to encode and how much need not be transmitted again; the third determines how many coding paths must be deployed.

**Core Idea: Preserve richer causal video latents before compression, reuse history that both sides can reconstruct during entropy coding and reconstruction, and give the first group a learned initial reference so it can follow the same coding path.**

## Method

### Overall Architecture

CGVC takes a sequence of RGB frame groups: an initial I-group and subsequent P-groups, with group size $T=4$ matched to the tokenizer's temporal stride. The widened-bottleneck tokenizer maps the current group into a perceptual latent space. The latent codec transforms and quantizes it, then encodes and decodes the bitstream using the cross-group causal cache, unified group reference, and space–channel–temporal entropy model. The tokenizer decoder reconstructs RGB frames from the decoded latents, while the pipeline retains state for the next group.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current RGB frame group"] --> B["Widened-bottleneck tokenizer"]
    B --> Q["Causal transform and quantization"]
    C["Cross-group causal cache"] -->|Temporal padding| Q
    D["Unified group reference"] -->|Supplies reference| E["Space–channel–temporal<br/>entropy model"]
    Q --> E
    E -->|Bitstream coding| F["Reconstructed latents → RGB"]
```

The diagram shows inference dependencies for a single group. The cache and reference draw on previously reconstructed state, except for the first group. The training loss optimizes parameters and is not part of this inference path.

### Key Designs

**1. Widened-bottleneck tokenizer: retain details the codec can still encode**

Figure 3 compares image tokenizers such as VQGAN and DC-AE with video tokenizers including LeanVAE, CV-VAE, and Wan2.2. Image tokenizers reach up to 120 FPS for 1080p reconstruction but generally perform worse on reconstruction quality and temporal consistency; video tokenizers exploit neighboring frames, usually at lower throughput. The authors choose LeanVAE for its quality–throughput trade-off and its native causal architecture, which does not wait for future frames to build bidirectional context. The 120 FPS figure describes tokenizer reconstruction, not end-to-end bitstream decoding.

The original encoder ends in a representation with only 16 channels. CGVC uses a lightweight projection to replace that bottleneck with 192 channels, matching the latent codec. It does not first pass through the original 16 channels and then attempt to recover lost information by expanding them. A wider representation preserves more detail but may also leave more information to encode; quantization and entropy coding, not channel count alone, determine the final bitrate.

**2. Cross-group causal cache: bridge group boundaries with reconstructed history**

CGVC replaces 2D convolutions in the latent codec with causal 3D convolutions so that transformations can access past context without reading the future. With a temporal kernel of size 3, the cache supplies the last two reconstructed features from the previous group as temporal padding; for the first group, two zero-padded dummy frames stand in for the missing history. The encoder updates its state from reconstructed features rather than source features unavailable to the decoder, so the cache adds no separate transmission.

Coherence within a group does not guarantee coherence between groups. If every group starts with zero padding, the first positions cannot see the previous group's tail even if later positions have temporal context. Quantization differences are more likely to reveal this border at very low bitrates. The cache reduces the context discontinuity; it does not eliminate buffering for the current group itself.

**3. Unified group reference: give the first group the same input interface**

CGVC substitutes a learned first-group reference for missing history, allowing I- and P-groups to share one latent codec and entropy model. The first-group reference is replicated spatially to match the current latent resolution, processed by a blank feature refiner, and concatenated with the I-group latent. A P-group instead takes reconstructed features from the previous group out of the buffer. This shares parameters and the coding path without forcing the two group types to have identical bitrate or reference information.

There are two distinct initializations: zero padding for the causal convolution cache and a learned initial feature for the unified group reference. The first establishes a valid convolution boundary; the second supplies a condition learned during training. They are not interchangeable.

**4. Space–channel–temporal entropy model: use history to predict symbol probabilities**

SCCTTX extends ELIC's spatial and channel context modeling. When history is available, the model aligns the buffered, quantized reconstruction of the previous group's latent and extracts a temporal prior; the first group's temporal condition instead comes from a refined, learned initial representation. For each channel group and spatial position in the current latent, a location-wise aggregation network takes spatial context, channel context, the temporal prior, and the hyperprior, and predicts the probability parameters needed for entropy coding.

Temporal reference can help transformations remain coherent, but it can also help the entropy model characterize the current symbols. The latter is what distinguishes this use of history from supplying it only to the reconstruction decoder. Once symbols are decoded, the reconstructed latent is buffered as input to the next group's prior. The convolution cache carries a short temporal receptive field, whereas the temporal prior here serves probability prediction; the two should not be treated as one state variable.

### A Worked Example

Consider the initial group and the P-group immediately after it. While coding the first group, the causal convolution sees two zero-padded positions, whereas the entropy model has a refined, learned reference. The receiver decodes the symbols under the same initial conditions and reconstructs the first group's RGB frames.

For the P-group, both sides already hold the last two reconstructed features from the first group, so the causal convolution can continue across the boundary. The entropy model now draws its temporal prior from the previous group's reconstructed latent. The second group transmits its own bitstream without separately sending those historical features or switching to a separate P model.

### Loss & Training

Training trades off bitrate, pixel distortion, and perceptual error. In Equation (1), $R$ is the rate term, $D$ is MSE scaled by $255^2$, and $P$ is the perceptual term implemented with DISTS, CLIP, and LPIPS; $X_t$ and $\hat X_t$ are the source and reconstructed groups:

$$
\mathcal{L}=\sum_t\left[w_t R(y_t)+\lambda\left(\lambda_d D(X_t,\hat X_t)+\lambda_p P(X_t,\hat X_t)\right)\right],\qquad w_t=\frac{1}{1+0.1t}.
$$

As written in the paper, $w_t$ multiplies the rate term, and inference bitrate is computed from the full bitstream size. The model trains on 17,496 OpenVid videos with a frame sampling stride of 3, using random $256\times256$ crops before high-resolution fine-tuning on $512\times512$ crops. AdamW uses a batch size of 4 and a learning rate of $5\times10^{-6}$; $\lambda_d=10^{-4}$ and $\lambda_p=1$. The anchor model uses $\lambda=0.5$, while variable-rate training uses $\{0.3,0.2,0.1,0.05\}$. Sharing the group model removes separate I/P codec training, not the paper's fine-tuning stages for resolution and loss.

## Key Experimental Results

### Main Results

Evaluation uses the first 96 frames of each HEVC, UVG, and MCL-JCV test sequence, converting 8-bit YUV 4:2:0 to RGB under BT.709. bpp is bits per pixel; lower DISTS and LPIPS indicate smaller perceptual differences. DISTS BD-Rate estimates the average relative bitrate difference over the comparable quality interval of two rate–perception curves, not the savings at any single point.

| Dataset or condition | Metric | Ours | Baseline | Difference |
|---|---|---|---|---|
| UVG | DISTS BD-Rate | 91.8% reduction | DCVC-RT | Lower bitrate at comparable perceptual scores |
| HEVC Class C | DISTS BD-Rate | 48.93% reduction | GLC-Video | Lower bitrate at comparable perceptual scores |
| RTX 5090, 1280×768 | Decoding FPS | 39.21 | GLC-Video: 6.62; DCVC-RT: 118.53 | 5.92× GLC-Video's throughput |
| RTX 5090, 1920×1088 | Decoding FPS | 19.61 | GLC-Video: 3.02; DCVC-RT: 71.37 | 6.49× GLC-Video's throughput |
| Table 1 complexity protocol | kMACs/pixel | 639.88 | GLC-Video: 3170.24; DCVC-RT: 205.26 | 79.82% lower than GLC-Video |

Throughputs are from Table 1. The text calls the two conditions 720p and 1080p; the exact table dimensions are retained here. The authors reran baselines with public implementations under a unified protocol and otherwise used published results. Some diffusion baselines in the original table were timed on an A800 and should not be treated as same-GPU comparisons.

### Ablation Study

| Config or comparison | Metric and source | Observation |
|---|---|---|
| Remove the decoder temporal cache | UVG Bosphorus, Ewarp, Figure 10 | Cross-group continuity degrades markedly; within-group consistency is affected less |
| Add high-resolution fine-tuning (HRF) | HEVC Class B/C rate–perception curves, Figure 11 | Marked improvement at 1080p and a small DISTS gain on 480p Class C |
| Add LPIPS loss during fine-tuning | HEVC Class B/C, LPIPS and DISTS, Figure 11 | LPIPS improves without degrading DISTS |
| Further fine-tune only reconstruction-related modules | HEVC Class B/C, Figure 11 | Further gains at both resolutions, with no added model complexity |

Figure 10 labels the full CGVC curve as 0.0099 bpp; it does not give a separate bitrate for the no-cache curve. Figure 11 compares successively added training strategies, not independent effects over every combination. The cached text does not expose reliable point-by-point values, so the table does not estimate them.

### Key Findings

- CGVC's rate–perception gains are clearest at low resolution. At very low bitrates on 1080p content, LPIPS is slightly worse than GLC-Video; at higher rates it is comparable or better. The low-resolution result does not generalize to the entire curve.
- Figure 9 evaluates within-sequence continuity using motion-aligned warping error Ewarp (lower is better) and the VBench Temporal Flickering score (higher is better). CGVC improves temporal performance over GLC-Video but does not match the best conventional or standard neural codecs on Ewarp; smoother reconstructions can have lower alignment error.
- The throughput advantage is relative to generative baselines and does not imply a speed advantage over DCVC-RT. RTX 5090 decoding is 19.61 FPS at 1920×1088; the 39.21 FPS at 1280×768 does not establish real-time decoding at 1080p.

## Highlights & Insights

- Widening a bottleneck does not necessarily increase transmission bitrate. The tokenizer can avoid irreversibly discarding detail first, leaving quantization and a learned probability model to decide which information is worth sending.
- Temporal continuity need not be handled solely by the reconstruction decoder. If both sides can reconstruct the same history from the decoded bitstream, that history can predict current symbol probabilities without transmitting a separate copy of the condition for each group.
- The first and later groups can differ in their input reference rather than the identity of the codec. A learned initial reference is worth comparing against a dedicated first-group model in other streaming codecs with a cold-start state.

## Limitations & Future Work

- The full CGVC codec is tested only with a LeanVAE backbone. Figure 3's tokenizer comparison does not swap backbones with the rest of the codec held fixed. A controlled sweep could vary bottleneck width under the same training budget and measure perceptual quality, bitrate, and end-to-end latency.
- Temporal evaluation uses the first 96 frames of each sequence, and the cache analysis in Figure 10 shows only one sequence. Long streams, shot changes, and behavior after resetting reference state need targeted evaluation.
- The paper reports stabilized throughput, not time to the first group. Measuring startup delay, group buffering, and per-group tail latency across devices would separate compute and buffering bottlenecks.

## Related Work & Insights

- **vs GLC-Video**: GLC-Video uses an image tokenizer for generative latent coding, while CGVC uses a causal video tokenizer and explicit temporal information in the entropy model. Table 1 and Figure 9 support throughput and temporal gains, respectively, but LPIPS at ultra-low rates on 1080p content remains an exception.
- **vs DCVC-RT**: Both aim for practical throughput. DCVC-RT uses implicit temporal modeling for distortion-oriented coding, whereas CGVC emphasizes perceptual quality at very low bitrates. The speed gap in Table 1 and the DISTS BD-Rate reduction on UVG reflect different objectives rather than a universal ranking.
- **vs ELIC**: ELIC supplies the entropy-modeling basis through spatial and channel context. CGVC extends that interface with a temporal prior from the previous group. Testing how decoded video history can be reused is more informative than simply increasing the capacity of the current group's probability predictor.

## Rating

- Novelty: 4/5. The group-boundary and cold-start designs work together, though most of the basic components build on prior methods.
- Experimental Thoroughness: 4/5. Rate–perception, temporal, and speed comparisons are provided, but controlled backbone and bottleneck-width ablations are missing.
- Writing Quality: 4/5. The mechanism and main results are traceable; the nominal resolutions in the runtime discussion need to be read alongside Table 1.
- Value: 4/5. The paper demonstrates a route to lightweight generative video coding and makes the speed gap to real-time distortion-oriented coding visible.

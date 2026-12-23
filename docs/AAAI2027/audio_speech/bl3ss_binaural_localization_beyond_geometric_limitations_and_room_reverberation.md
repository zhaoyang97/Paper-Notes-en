---
title: >-
  [Paper Note] BL3SS: Binaural Localization Beyond Geometric Limitations and Room Reverberation
description: >-
  [AAAI2027][Audio & Speech][Binaural localization] BL3SS combines per-ear spectral modeling, adaptive interaural fusion, and object slots to localize static sound sources in unseen rooms.
tags:
  - AAAI2027
  - Audio & Speech
  - Binaural localization
  - Room reverberation
  - Object slots
content_hash: acc93e13dc73f5b4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/audio_speech/bl3ss_binaural_localization_beyond_geometric_limitations_and_room_reverberation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/audio_speech/bl3ss_binaural_localization_beyond_geometric_limitations_and_room_reverberation/) for clean math rendering, diagrams, and cross-venue search.

# BL3SS: Binaural Localization Beyond Geometric Limitations and Room Reverberation

**Conference**: AAAI2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.03887](https://arxiv.org/abs/2612.03887)  
**Area**: Audio & Speech  
**Keywords**: binaural sound source localization, head-related transfer function, room reverberation, object slots  
**Web**: [https://en.papernotes.org/AAAI2027/audio_speech/bl3ss_binaural_localization_beyond_geometric_limitations_and_room_reverberation/](https://en.papernotes.org/AAAI2027/audio_speech/bl3ss_binaural_localization_beyond_geometric_limitations_and_room_reverberation/)  

## TL;DR
BL3SS extracts per-ear spectral cues from complex binaural spectrograms, fuses the two ears adaptively, and predicts the locations and activity of multiple sources through object slots, reducing localization errors in tests with unseen simulated and measured room responses.

## Background & Motivation
A stationary binaural receiver has just one interaural axis. Interaural time differences (ITDs) and interaural level differences (ILDs) provide lateral cues but cannot by themselves distinguish directions on the cone of confusion that differ in front–back orientation or elevation. The head-related transfer function (HRTF), shaped by scattering around the head and torso, leaves direction-dependent peaks and notches in each ear's spectrum. Coarse frequency bands or premature channel fusion can obscure those features, and room reflections further color the spectrum. Rather than relying on additional cues from head movement, the study asks how much a stationary receiver can recover from the recording itself.

When several sources overlap, their cues are superimposed. A model that emits only one prediction per sector struggles to report two sources in the same sector; if the direction vector also represents activity through its length, supervision on silent frames changes the target used for directional regression. **Core Idea**: Preserve each ear's spectral fingerprints before adaptively fusing the ears, then use object slots unconstrained by spatial bins to predict locations and activity separately.

## Method

### Overall Architecture
The input is a pair of waveforms. The complex spectrogram input preserves both magnitudes for identifying spectral notches and phases for modeling interaural differences. Per-ear spectral encoding extracts the two sets of cues before dynamic interaural fusion models their relationships. Slot-wise decoding then converts the fused features into frame-level source predictions. The diagram shows multi-source inference; training-time label assignment is not part of this path.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Binaural waveforms"] --> B["Complex spectrogram input"]
    B --> C["Per-ear spectral encoding"]
    C --> D["Dynamic interaural fusion"]
    D --> E["Slot-wise decoding"]
    E --> F["Per slot and frame:<br/>direction, distance, activity probability"]
```

### Key Designs

**1. Complex spectrogram input: retain directional cues before learning**

BL3SS applies a short-time Fourier transform (STFT) to each waveform and stacks real and imaginary parts along the feature dimension rather than converting the input to log magnitude or handcrafted interaural differences. Per-bin magnitude and phase remain recoverable from the input, allowing the network to identify ear-specific spectral notches and low-frequency interaural phase relationships. This is a property of the input representation, not a guarantee that later convolutional patching is invertible.

**2. Per-ear spectral encoding: identify spectral shapes within each ear first**

The two complex spectrograms pass independently through an encoder with shared weights. A gated convolution produces features in one branch and controls their passage in another, using stride 3 for patching. Subsequent factorized DeFTAN blocks model time and frequency separately. The time branch keeps a conventional feed-forward network, whereas the frequency branch uses Mamba-FFN so widely separated frequency bands can contribute to the recognition of patterns of peaks and notches. Weight sharing puts both ears in a common representation space without averaging them before fusion.

**3. Dynamic interaural fusion: learn how to combine ears at each time–frequency position**

Two weight-shared Cross DeFTAN branches take queries from one ear and keys and values from the other, modeling both time and frequency axes. Swapping the query side produces a complementary representation. A $1\times1$ convolution and sigmoid on the concatenated features yield the gate tensor $\sigma$, which mixes the two branches as in Eq. (1):

$$
z_{\mathrm{inter}}=\sigma\odot z_{L\to R}+(1-\sigma)\odot z_{R\to L}.
$$

The gate has a separate coefficient for every channel, frequency, and frame, rather than a fixed mixing ratio for a whole recording. A final DeFTAN block refines the fused features. Compared with direct subtraction, this allows input-dependent interaction. The WDR ablation supports its contribution to continuous angular precision in particular; it does not show that the model explicitly separates direct sound from reflections.

**4. Slot-wise decoding: separate sources, and separate direction from activity**

A $3\times3$ 2D convolution expands the channel dimension from $C$ to $S_{\max}C$, then splits it into $S_{\max}$ object features; the experiments use $S_{\max}=3$. Slots are not spatial sectors: two slots can yield nearby continuous directions, and neither outputs a separated waveform. A convolutional recurrent neural network (CRNN) localization head shares weights across slots and retains the frame-level states of a bidirectional GRU to predict unit direction vectors and distance-class distributions. A separately parameterized CRNN estimates activity probabilities, so a direction vector's magnitude need not encode whether a slot is active.

The dedicated single-source model in Table 1 has neither an object splitter nor an activity head. It time-averages the localization head's GRU states before emitting one direction and distance distribution per clip. This is a different protocol from frame-level inference with one source present in the multi-source model.

### Loss & Training
In multi-source training, the direction-of-arrival (DOA) loss measures the great-circle angle between predicted and reference unit vectors. Both that loss and distance-class cross-entropy are averaged over ground-truth-active frames only. Activity uses binary cross-entropy over all slots and frames, and the three losses are added directly. There are 5 distance classes centered from 0.5 to 2.5 m at 0.5 m intervals. The class probabilities can weight those centers to obtain a continuous distance estimate.

For two or more sources, permutation-invariant training (PIT) assigns labels using the DOA loss. With one source, training anchors it to slot 1 and supervises the other slots as inactive. Evaluation uses clip-level DOA-based alignment without the slot 1 anchor. The activity target comes from per-source normalized binaural root-mean-square loudness: a frame is active when it exceeds 0.3 of the sample peak. The detection threshold at evaluation is 0.5.

The default audio sample rate is 16 kHz, with an STFT window, hop, and FFT size of 640, 320, and 640 samples, respectively. Training uses Adam with batch size 16, learning rate $10^{-4}$, and no weight decay. It uses cosine annealing over 150 epochs, selects by validation loss, and has an early-stopping patience of 30 epochs.

## Key Experimental Results

### Main Results
Treble10 uses 7 training rooms and 3 held-out simulated rooms. Training also includes anechoic scenes rendered with the KU100 HRTF. BBC and WDR test mixtures are rendered with measured binaural room impulse responses (BRIRs), without target-room fine-tuning. BBC samples multiple elevations but its measurements extend only from −26° to +90°; WDR is near-horizontal and lacks distance labels. Multi-source evaluation imposes no minimum angular separation. In Treble10 training and test scenes, inter-source separations below 45° occurred in 46% and 56% of scenes, respectively.

The table selects results from Tables 1 and 2. Angular distance (AD) is the great-circle angle. The front–back confusion (FBC) rate is the fraction of estimates in the wrong front–back hemifield, and ER20 is the fraction with angular errors above 20°. Two complementary metrics are the absolute difference between arcsine-projected angles along the interaural axis, and the smaller wrapped azimuth error to the reference or its front–back mirror. Relative distance error (RDE) divides absolute distance error by reference distance; F1 measures activity detection. Angular errors are in degrees, and FBC and F1 are percentages.

| Dataset and protocol | Baseline | AD: baseline → BL3SS | FBC: baseline → BL3SS | F1: baseline → BL3SS |
| --- | --- | ---: | ---: | ---: |
| Treble10, clip-level single-source | DSpAST | 18.53 → 6.19 | 12.31 → 4.03 | — |
| BBC, clip-level single-source | DSpAST | 18.28 → 13.88 | 9.45 → 6.48 | — |
| WDR, clip-level single-source | DSpAST | 18.71 → 11.96 | 9.85 → 5.13 | — |
| Treble10, frame-level two-source | Krause et al., multi-ACCDOA variant | 28.49 → 18.90 | 14.24 → 10.99 | 58.89 → 62.87 |
| BBC, frame-level two-source | Krause et al., multi-ACCDOA variant | 29.76 → 22.17 | 11.92 → 10.55 | 60.83 → 62.26 |
| BBC, frame-level three-source | Krause et al., multi-ACCDOA variant | 40.82 → 33.85 | 22.11 → 20.26 | 68.74 → 76.10 |

On the two-source test constructed from measured BBC room responses, BL3SS lowers per-source angular distance from 29.76° to 22.17°. Table 2 changes both the backbone and the output objective, so the gains cannot be attributed entirely to the slots or activity head. The BiEAR experiment in Table 3 keeps BiEAR's sector classification head and swaps the encoder before retraining under the same protocol. For example, three-source azimuth mean absolute error in the lecture hall falls from 8.79° to 6.15°. This is not a direct comparison with continuous slot-based output.

### Ablation Study
AD is in degrees and F1 is in percentages. Each comparison is within its stated protocol, not across the clip-level and frame-level settings.

| Dataset and control | Reference → variant | AD | F1 | Source |
| --- | --- | ---: | ---: | --- |
| Treble10, clip-level single-source | Per-ear encoding → early left–right stacking | 6.19 → 7.78 | — | Table 1 |
| Treble10, clip-level single-source | Frequency Mamba → time Mamba | 6.19 → 7.41 | — | Table 1 |
| Treble10, clip-level single-source | Complex spectrogram → log magnitude | 6.19 → 10.51 | — | Table 1 |
| WDR, clip-level single-source | Cross-attention → direct subtraction | 11.96 → 12.79 | — | Encoder ablation text |
| Treble10, frame-level single-source, fixed BL3SS backbone and slot splitter | ACCDOA objective → separate heads | 26.50 → 13.71 | 55.02 → 97.22 | Supplement Table 8 |
| Treble10, frame-level single-source, only single-source training assignment changed | Standard PIT → slot 1 anchoring | 9.71 → 13.71 | 35.91 → 97.22 | Supplement Table 4 |

### Key Findings
- On WDR, direct subtraction raises AD but changes FBC only from 5.13% to 5.16%. Correcting front–back reversals does not explain all of the fusion module's gains.
- Anchoring sacrifices angular precision in the frame-level single-source setting but makes activity detection markedly more reliable. Clip-level assignment does not guarantee frame-level slot stability: retention is 95–97% with two sources and 88–89% with three.
- Raising the Spatial Audio benchmark sample rate from 16 kHz to 32 kHz lowers AD from 13.78° to 10.11°, but its distance error rate (DER) rises from 17.43% to 18.37%. The directional gains do not extend to distance in this comparison.

## Highlights & Insights
- Measuring front–back flips separately from fine angular deviations makes it easier to distinguish what per-ear spectral cues and interaural fusion contribute. Two models with nearly identical wrong-hemifield rates can still differ in how far they deviate from the correct cone of confusion.
- Slots remove the exclusivity of a spatial grid but do not remove identifiability or capacity limits. Closely spaced pairs and varying source counts are more informative tests of this design than scenes whose sources are already well separated.
- Target assignment serves directional regression, but it also determines how consistently each slot receives activity supervision. Table 4 shows that choosing the assignment rule with the lowest angular error can produce a detector that cannot reliably indicate which predictions are usable.

## Limitations & Future Work
- With an unseen MIT KEMAR HRTF, BL3SS single-source AD rises to 33.4°, though it remains below the baselines at approximately 41–45°. Transfer across rooms does not imply transfer across listeners or devices; multi-HRTF training and listener conditioning remain to be tested.
- Sources are spatially static, so frame-level predictions primarily capture changes in activity. The results do not establish moving-source tracking performance, and three slots cap the number of sources the current system can represent concurrently.
- BBC and WDR supply measured room responses rather than live multi-source recordings of changing scenes. Future work could test direction, activity, and slot identity switches jointly on recordings with moving and overlapping sources.

## Related Work & Insights
- **vs BiEAR**: BiEAR uses sector classification for multiple directions. The full BL3SS model uses continuous slot outputs, but the encoder comparison retains BiEAR's sector head so backbone gains are not credited for a change in output protocol.
- **vs multi-ACCDOA**: Multi-ACCDOA represents direction and activity through the orientation and length of a single vector. BL3SS regresses unit directions and predicts activity separately. The supplementary fixed-backbone comparison still shows differences in angular precision, but distance accuracy does not shift consistently in the same direction.
- **vs DeepASA**: BL3SS borrows object slots from object-oriented acoustic scene analysis. Its contribution centers on binaural spectral and cross-ear modeling, source location outputs, and evaluation designed around geometric ambiguity.

## Rating
- Novelty: 4/5. Per-ear spectral modeling and dynamic interaural fusion target distinct binaural cues, while the slots and factorized backbone build on prior work.
- Experimental Thoroughness: 4/5. Held-out rooms, measured responses, and assignment ablations cover several questions, but moving sources and broader cross-device testing are absent.
- Writing Quality: 4/5. The method and metric definitions are clear, although some key controls require cross-checking the main text against the supplement.
- Value: 4/5. The paper offers a concrete way to evaluate both binaural localization and its geometric errors under static reverberant conditions.

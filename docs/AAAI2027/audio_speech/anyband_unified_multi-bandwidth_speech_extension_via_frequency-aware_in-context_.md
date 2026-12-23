---
title: >-
  [Paper Note] AnyBand: Unified Multi-Bandwidth Speech Extension via Frequency-Aware In-Context Spectral Infilling
description: >-
  [AAAI 2027 (acceptance reported by the authors only)][Audio & Speech][speech bandwidth extension] AnyBand formulates speech bandwidth extension across different cutoffs as conditional infilling of the missing high band, achieving the lowest full-band and high-band log-spectral distances at standard input sampling rates on VCTK and EARS without leading on every perceptual metric.
tags:
  - "AAAI 2027 (acceptance reported by the authors only)"
  - "Audio & Speech"
  - "speech bandwidth extension"
  - "spectral infilling"
  - "conditional flow matching"
  - "frequency attention"
  - "curriculum learning"
content_hash: 7637d9a465015850
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/audio_speech/anyband_unified_multi-bandwidth_speech_extension_via_frequency-aware_in-context_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/audio_speech/anyband_unified_multi-bandwidth_speech_extension_via_frequency-aware_in-context_/) for clean math rendering, diagrams, and cross-venue search.

# AnyBand: Unified Multi-Bandwidth Speech Extension via Frequency-Aware In-Context Spectral Infilling

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2608.00572](https://arxiv.org/abs/2608.00572)  
**Area**: Audio & Speech  
**Keywords**: speech bandwidth extension, spectral infilling, conditional flow matching, frequency attention, curriculum learning  
**Web**: [https://en.papernotes.org/AAAI2027/audio_speech/anyband_unified_multi-bandwidth_speech_extension_via_frequency-aware_in-context_/](https://en.papernotes.org/AAAI2027/audio_speech/anyband_unified_multi-bandwidth_speech_extension_via_frequency-aware_in-context_/)  

## TL;DR

AnyBand formulates speech bandwidth extension across different cutoffs as conditional infilling of the missing high band, achieving the lowest full-band and high-band log-spectral distances at standard input sampling rates on VCTK and EARS without leading on every perceptual metric.

## Background & Motivation

Telephony, compression, and recording equipment can limit speech bandwidth. Interpolating a low-rate waveform to a higher sampling rate makes the samples denser but cannot recreate frequencies that were never recorded. A generative model can use pronunciation, pitch periodicity, and temporal envelopes in the low band to synthesize plausible high frequencies, but several plausible continuations can fit the same observed signal, especially at low cutoffs.

NU-Wave 2 already handles multiple inputs through bandwidth conditioning, and Fre-Painter varies the masked region to cover different bandwidths. AnyBand asks how a single model can directly exploit whatever each utterance retains, rather than treating cutoff points as fixed conversion settings. F5-TTS suggests that known speech can provide acoustic context for infilling; here, however, the known and unknown regions are separated along the frequency axis within the same frame. **Core Idea**: Use the visible low band both as an acoustic prompt for the utterance and to delimit the missing region, then use one generator to fill high bands of different widths.

## Method

### Overall Architecture

AnyBand conditions on a low-band log-mel spectrogram, fills only the missing frequencies above the cutoff, and uses Vocos to synthesize a 48 kHz speech waveform. **Low-Band Prompt and Missing-Band Modeling** separates the clean condition from the noisy full-band state, while **Frequency-Aware Velocity Prediction** uses a frequency encoder, temporal DiT, and frequency decoder to produce the velocity field for sampling. **Endpoint Multi-View Refinement** supplies training supervision only; at inference time, the observed low band is copied back after integration and before waveform synthesis.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Band-limited speech"] --> B["Low-Band Prompt and<br/>Missing-Band Modeling"]
    B --> C["Frequency-Aware<br/>Velocity Prediction"]
    C -->|Inference: Heun integration| E["Restore low band<br/>Vocos synthesis"]
    C -->|Training: near-endpoint rollout| D["Endpoint Multi-View<br/>Refinement"]
    D -.->|Training only: gradients| C
    E --> F["48 kHz waveform"]
```

### Key Designs

**1. Low-Band Prompt and Missing-Band Modeling: one task with variable gaps**

The model operates on a fixed mel-frequency grid. A binary mask marks bins above the cutoff as missing, and this boundary is shared across the utterance. The prompt retains the low band and sets the remaining positions to zero. The mask constructs the prompt, restricts the training error, and defines the final splice; the generator does not receive it directly or use a separate scalar cutoff embedding. Continuously sampled cutoffs still map to a finite set of mel-bin boundaries, so continuity describes the training distribution, not an unlimited frequency resolution.

The generator sees two streams: the clean low-band prompt and the full-band state that changes during integration. The latter includes low-band positions, but the observation does not overwrite them at every step; the mask is used to copy those values back only at the end. Exact copying in the mel domain therefore does not imply sample-by-sample preservation of the low band in the waveform synthesized by the vocoder.

**2. Frequency-Aware Velocity Prediction: gather within-frame cues, then track them over time**

Each frame contains 128 mel-bin tokens. A token concatenates the noisy value and prompt value at the same bin, projects them, and adds a learned frequency positional embedding. Frequency-axis self-attention lets upper and lower bins exchange information directly. A learned query then pools the frequency tokens into one vector per frame so that the temporal backbone does not have to process every time–frequency position jointly. Projected fundamental frequency (F0) and voiced/unvoiced (V/UV) features are added to the frame vectors; these cues come from the band-limited waveform, not the clean target.

The temporal DiT tracks changes in speech sounds, pitch, and envelopes across frames. The frequency decoder then broadcasts each updated frame vector over the bins, differentiates them with learned frequency positional embeddings, and uses frequency-axis self-attention and a shared readout to produce a velocity at each time–frequency position. This factorization captures relationships among frequency bins without infilling each time frame independently. DiT denotes the backbone here; the learning objective is conditional flow matching rather than diffusion noise regression.

**3. Endpoint Multi-View Refinement: judge high-band structure near the finished spectrum**

Pointwise velocity error does not directly tell whether high-band energy rises and falls with the observed low band or whether voiced harmonics fall at the right frequencies. Refinement integrates from Gaussian noise to $t_e=0.8$ without tracking gradients, then reaches the endpoint with 8 differentiable Heun steps. The discriminators see a spectrum with the observed low band restored, not a heavily noisy intermediate state. Back-propagating only through the tail also avoids storing gradients for the full integration trajectory.

Three discriminator views evaluate the same output through different representations. The multi-scale spectral discriminator checks local patterns at the original, half, and quarter temporal resolutions. The cross-band discriminator groups mel bins into 16 subbands, standardizes each temporal envelope, and forms a low-band reference weighted by the observed fractions; it then examines local co-variation with that reference alongside the observed-fraction map. The harmonic discriminator samples the first 12 integer multiples of F0 and receives an observed-harmonic mask and a voicing map. During refinement, it also treats real spectra paired with mismatched F0/V/UV as negatives, so a realistic-looking spectrum is insufficient evidence of a match.

### A Worked Example

For the 6 kHz input sampling rate used in the experiments, the Nyquist cutoff is 3 kHz. The prompt retains mel bins at or below that cutoff, and the same band-limited utterance supplies pitch and voicing. A separate noise state is initialized across all bins.

At each sampling step the model predicts conditional velocity from the prompt and auxiliary cues, then combines it with unconditional velocity to guide integration. After 50 Heun steps, the prompt overwrites the mel bins at and below the cutoff, and Vocos converts the combined spectrum to a 48 kHz waveform. The 6 kHz input is a nonstandard test setting within the training range, not evidence of extrapolation to lower or higher cutoffs.

### Loss & Training

Let $X$ denote the target full-band log-mel spectrogram, and let $A_k$ equal 1 above the cutoff and broadcast over time. At flow time $t$, the state $X_t=tX+(1-t)\epsilon$ interpolates between Gaussian noise and the target. For predicted velocity $\hat v_\theta$, Eqs. (6)–(8) can be written in this notation as:

$$
\mathcal{L}_{\mathrm{flow}}=\mathbb{E}\left[\frac{\|A\odot(X-\epsilon-\hat v_\theta)\|_2^2}{T\sum_k A_k}\right].
$$

The denominator counts missing time–frequency elements rather than the full spectrogram, so examples with more missing bins do not automatically carry more loss weight. During 300 epochs of pretraining, Easy-to-Balanced initially favors high cutoffs within the 1–16 kHz range, letting the model learn to extend a frequency boundary when ample context is available. Cosine annealing then moves the sampler to a continuous uniform distribution. The bias strength is $\beta=4$ and the annealing fraction is $\rho=0.7$. Jointly dropping the prompt and F0/V/UV with probability 0.1 trains the unconditional branch for classifier-free guidance.

Another 200 epochs of adversarial refinement use continuous uniform cutoff sampling. The generator retains the flow loss and adds adversarial and intermediate feature-matching losses from the three discriminators, weighted by 0.1 and 2.0, respectively. At inference time, guidance adds 1.4 times the difference between conditional and unconditional velocity to the unconditional velocity. The discriminators are not used in sampling.

## Key Experimental Results

### Main Results

The in-domain VCTK test holds out speakers p225–p228, and out-of-domain evaluation uses 50 utterances from 10 EARS speakers. Appendix B.1 notes that systems share the VCTK split and nominal cutoffs while retaining their native input preprocessing; some baselines are fine-tuned from public checkpoints. The selected results below come from Tables 1–2. Input sampling rate is twice the cutoff. Log-spectral distance (LSD) is computed on final waveforms: for each frame, take the root mean square of log-power differences over the chosen frequency range and then average over time. LF-LSD and HF-LSD restrict the range to bins at or below, and above, the cutoff, respectively.

| Dataset | Input sampling rate | Metric | AnyBand | Best baseline in setting | Absolute reduction |
| --- | --- | --- | ---: | --- | ---: |
| VCTK | 2 kHz | LSD | 1.248 | Fre-Painter 1.323 | 0.075 |
| EARS | 2 kHz | LSD | 1.546 | AudioSR 1.958 | 0.412 |
| VCTK | 16 kHz | HF-LSD | 1.092 | Fre-Painter 1.212 | 0.120 |
| EARS | 16 kHz | HF-LSD | 1.085 | AudioSR 1.150 | 0.065 |
| VCTK (nonstandard) | 6 kHz | HF-LSD | 1.177 | FLowHigh 1.278 | 0.101 |
| VCTK (nonstandard) | 12 kHz | HF-LSD | 1.093 | Fre-Painter 1.255 | 0.162 |

On EARS with 2 kHz inputs, AnyBand achieves a full-band LSD of 1.546, compared with 1.958 for AudioSR, the strongest baseline in that setting. Leading on both spectral distances across both main tables does not imply a clean sweep on perceptual metrics: at 4 kHz on EARS, AnyBand's NISQA of 3.690 trails AudioSR's 3.739. NISQA predicts overall speech quality, COL is its coloration dimension, and STOI measures intelligibility.

### Ablation Study

The selected results from Tables 4 and 7 hold the VCTK input sampling rate at 16 kHz and compare removing components or omitting the second stage. Cross-band and harmonic discrimination do not improve every metric in the same direction.

| Config | LSD ↓ | HF-LSD ↓ | NISQA ↑ | Note |
| --- | ---: | ---: | ---: | --- |
| Full model | 0.974 | 1.092 | 3.936 | All three discriminators and frequency modules |
| Without frequency modules | 1.038 | 1.159 | 3.772 | Replaced by frame-wise linear projections |
| Without F0/V/UV | 1.035 | 1.125 | 3.758 | Both pitch and voicing conditions removed |
| Without multi-scale spectral discriminator | 1.124 | 1.206 | 3.673 | Other two discriminator branches retained |
| Without cross-band discriminator | 0.998 | 1.076 | 3.847 | High-band spectral distance is slightly lower |
| Without harmonic discriminator | 1.012 | 1.098 | 3.760 | Effect varies by metric |
| Without Stage 2 | 1.123 | 1.217 | 3.678 | Flow pretraining only, with less training overall |

### Key Findings

- The curriculum does more than widen coverage. Across the four nonstandard rates in Table 5, mean HF-LSD is 1.226 with discrete uniform, 1.179 with continuous uniform, and 1.154 with Easy-to-Balanced. The three settings change only the Stage-1 cutoff sampler. At the standard 16 kHz input, however, discrete uniform slightly beats the curriculum on HF-LSD, 1.080 versus 1.092 (Table 3).
- The difference persists after matching parameter counts. In Table 8, the frame-wise MLP control has 22.2542M parameters and the full generator has 22.2540M, with mean LSD values of 1.170 and 1.122, respectively. This weakens a parameter-count explanation but does not control for computation.
- The 15-listener test in Figure 4 covers 8–24 kHz inputs. The authors report the highest quality ratings for AnyBand at most tested rates, but the original full-band reference still scores higher. The appendix uses MOSNet to cover narrower inputs such as 2 kHz; that proxy only analyzes 16 kHz audio and cannot evaluate reconstruction above 8 kHz.

## Highlights & Insights

- Conditioning on the observed spectrum tells the same generator both how much is known and what was observed. Unlike a scalar cutoff label alone, the prompt gives each missing bin access to low-frequency details from the same utterance.
- Giving the cross-band discriminator an observation fraction per subband avoids forcing a subband that straddles the cutoff into an all-observed or all-generated category. The approach could transfer to other spectral infilling tasks, provided cross-band synchrony holds for the target signals.
- Putting physical cues in discriminators rather than post-processing shapes the training output without running three additional networks at deployment. The ablation also shows why perceptual coherence and minimum high-band spectral error should not be treated as interchangeable.

## Limitations & Future Work

- The main experiments vary nominal cutoffs rather than unknown channels, real codec artifacts, or time-varying cutoffs. The nonstandard rates also lie within the continuous training range. Testing real band-limited recordings and deliberately misestimated cutoffs would help assess blind bandwidth extension.
- The true high band is not uniquely determined by the low band, and the low-band preservation constraint holds directly only in mel space. Further work could separate waveform changes introduced by the vocoder from high-band errors introduced by the generator.
- In Appendix Table 10, the end-to-end real-time factor (runtime divided by audio duration) is 0.5139 on a single GPU in FP32 with batch size 1, versus 0.0161 for FLowHigh. The 50-step guided integration dominates cost, so low-latency use warrants testing the quality cost of fewer steps or distillation.

## Related Work & Insights

- **vs NU-Wave 2**: Both handle several source bandwidths. NU-Wave 2 gives the diffusion process a bandwidth condition; AnyBand uses a clean low-band spectral prompt and missing-band loss to delimit generation.
- **vs Fre-Painter**: Both use variable masks to represent high-band restoration. Fre-Painter relies on masked-autoencoder pretraining, while AnyBand directly learns a missing-band flow conditioned on the observed band.
- **vs F5-TTS**: AnyBand retains the temporal DiT but moves infilling to the frequency axis and introduces explicit frequency modeling on both sides of the temporal backbone.

## Rating

- Novelty: 4/5. Multi-bandwidth modeling and masking are not new, but the combination of frequency-axis conditional flow and multi-view refinement fits the problem.
- Experimental Thoroughness: 4/5. Two speech datasets and several ablations are covered, but real channels and cutoffs outside the training range are not systematically tested.
- Writing Quality: 4/5. The main method and appendix protocols complement each other, though the distinction between input rate and cutoff requires care.
- Value: 4/5. The design is directly relevant to using one model across bandwidths, but sampling cost limits low-latency use.

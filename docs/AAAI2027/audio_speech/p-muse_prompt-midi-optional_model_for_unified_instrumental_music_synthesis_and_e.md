---
title: >-
  [Paper Note] P-MUSE: Prompt-MIDI-Optional Model for Unified Instrumental Music Synthesis and Editing
description: >-
  [AAAI 2027][Audio & Speech][MIDI-to-Music] P-MUSE uses flow matching to synthesize and locally edit instrumental audio with or without MIDI aligned to the reference recording.
tags:
  - AAAI 2027
  - Audio & Speech
  - MIDI-to-Music
  - Instrument Timbre
  - Flow Matching
content_hash: 27a1412b87042366
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/audio_speech/p-muse_prompt-midi-optional_model_for_unified_instrumental_music_synthesis_and_e/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/audio_speech/p-muse_prompt-midi-optional_model_for_unified_instrumental_music_synthesis_and_e/) for clean math rendering, diagrams, and cross-venue search.

# P-MUSE: Prompt-MIDI-Optional Model for Unified Instrumental Music Synthesis and Editing

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2608.01920](https://arxiv.org/abs/2608.01920)  
**Area**: Audio & Speech  
**Keywords**: MIDI-to-music, instrument timbre, local audio editing, flow matching, classifier-free guidance  
**Web**: [https://en.papernotes.org/AAAI2027/audio_speech/p-muse_prompt-midi-optional_model_for_unified_instrumental_music_synthesis_and_e/](https://en.papernotes.org/AAAI2027/audio_speech/p-muse_prompt-midi-optional_model_for_unified_instrumental_music_synthesis_and_e/)  

## TL;DR

P-MUSE uses one flow matching model to generate or locally edit instrumental waveforms from target MIDI, learns in stages to use reference recordings with or without aligned MIDI, and improves FAD, timbre similarity, and onset F1 in generation groups with matched baselines.

## Background & Motivation

MIDI specifies which notes play, when they start, and how hard they are struck, but the same pitches, rhythms, and velocities can sound different on different instruments. MIDI-to-music (MTM) therefore needs a separate condition for sound. CTD and TokenSynth derive timbre conditions from reference audio and work when no reference MIDI is available. MIDI-VALLE instead relates reference MIDI events to the corresponding waveform, giving the model more evidence to separate performance content from acoustic characteristics, but requiring aligned reference MIDI at inference time.

The challenge is not simply to make a field nullable. The same weights must know how to use reference audio when the field is empty and how to exploit cross-modal alignment when it is present. The authors argue that jointly training a timbre encoder is constrained by limited timbre diversity in public instrumental datasets; dynamic envelopes and rich harmonics are also difficult to compress into a stable identity vector. A second practical problem is that generating a new passage only requires following the target MIDI, while a local edit must also fit back into the original recording. Neither task necessarily needs its own model.

**Core Idea**: Learn to use aligned MIDI and audio first, then progressively remove or add reference conditions while treating both full-segment generation and local editing as infilling a target region.

## Method

### Overall Architecture

Target MIDI always specifies the notes to render, even when reference MIDI is unavailable; Fill-in-the-Middle and Prompt Assembly determines which clean audio the model can use as reference. The Frame-Aligned Flow Matching Backbone combines MIDI, visible mel features, and the current noisy state, and a vocoder decodes the final mel representation into a generated or locally edited instrumental waveform. The Progressive Prompt Curriculum changes which conditions are visible during training only; inference can use Tail-Drop to turn off guidance late in sampling.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Target MIDI<br/>Reference audio and optional reference MIDI"] --> B["Fill-in-the-Middle<br/>and Prompt Assembly"]
    B --> C["Frame-Aligned Flow<br/>Matching Backbone"]
    T["Progressive Prompt<br/>Curriculum"] -.->|Training only: changes visible conditions| C
    C -->|Inference: stepwise integration| D["Tail-Drop"]
    D --> E["Vocoder decoding<br/>Instrumental waveform"]
```

### Key Designs

**1. Fill-in-the-Middle and Prompt Assembly: separate retained context from the notes to regenerate**

Training divides an aligned instrumental passage into a prefix, a target middle, and a suffix, then hides the clean mel spectrogram in the middle. Generation can retain just a prefix; local editing uses visible context on both sides to constrain the masked region. The model receives the edited target MIDI rather than being asked to infer from a sentence which note to remove. Its job is to render the score into audio that fits the recording.

A paired prompt supplies audio with aligned MIDI; a style prompt supplies reference audio without aligned MIDI; a mixed prompt adds an audio-only reference before the paired context. The unpaired audio still carries timbre even though there are no symbolic events at those reference positions. Keeping target and reference MIDI separate matters because it is the latter that may be missing, not the score to render.

**2. Frame-Aligned Flow Matching Backbone: place score events on their corresponding audio frames**

Single-track MIDI is rasterized into a two-channel piano roll. The velocity channel carries note and performance dynamics information, while the onset channel distinguishes the start and sustain of a note. Separate multilayer perceptrons project the channels, then feature-wise linear modulation (FiLM) uses onset features to modulate velocity features. The same pitch and velocity can thus have different representations during attack and sustain. The piano roll and mel spectrogram share a 50 Hz time grid, so the model need not infer where each discrete unit lands as it would with text-to-speech.

At each frame, MIDI tokens, masked clean mel features, and the current noisy mel state are concatenated and projected into a DiT-based flow matching Transformer. It predicts the clean mel endpoint rather than directly outputting velocity; training and sampling derive velocity from that endpoint estimate. Appendix D reports 481.3M parameters excluding the vocoder. A Vocos vocoder decodes the generated 128-dimensional mel spectrograms into 24 kHz waveforms.

**3. Progressive Prompt Curriculum: learn from paired evidence before adapting to missing prompt MIDI**

Stage 1 uses the full dataset for paired-prompt in-context learning (ICL). The entire MIDI condition is zeroed with probability 0.3 during training, teaching the model to predict both with the full condition and with MIDI removed for the guidance contrast. Removing only reference MIDI at inference time from this checkpoint raises FAD from 0.773 to 0.855 and lowers onset F1 from 73.3% to 68.6% (Table 1). The checkpoint still works, but has not yet adapted to style prompting.

Stage 2 fine-tunes on a high-quality subset using only a prefix and target region. MIDI dropout is triggered with probability 0.5; when triggered, it removes either all MIDI or only the reference MIDI with equal probability. The latter preserves the target score, letting the model learn to use reference audio for timbre and target MIDI for musical content. Stage 3 restores the three infilling layouts and prepends a style reference to the paired context while keeping the earlier prompt modes usable. Each stage starts from the preceding checkpoint and expands the available condition combinations without introducing a separate backbone per task.

**4. Tail-Drop: guide early structure, then switch to the dropped-condition field**

Classifier-free guidance (CFG) adds a scaled contrast between the conditioned and dropped-condition velocities to the conditioned velocity. Tail-Drop starts at the Gaussian noise endpoint with standard CFG and switches directly to the dropped-condition field at threshold $\tau$. This differs from setting the guidance scale to zero while retaining the conditioned field. For P-MUSE, dropping the condition means zeroing MIDI, not deleting all visible audio context. Appendix D specifies a 25-step first-order Euler solver; skipping the second branch late in sampling saves field evaluations rather than integration steps.

Under a finite dataset, an independent Gaussian start, and a linear path, the paper analyzes two extremes. For class conditioning, the ideal field uses a posterior-weighted mean over endpoints within the class. If instance conditioning uniquely identifies the endpoint, the velocity along the corresponding real path is the endpoint minus the start, pointing toward the same endpoint throughout (Eqs. 7–9, Appendix A). Detailed MIDI and timbre references may bring the task closer to the second case, but performances and recordings still admit multiple realizations. Figure 3 constructs intermediate states from 4,000 ground-truth endpoints and finds that dropping guidance helps FAD and onset F1 when integration starts late enough. This is a diagnostic probe, not access to ground truth at inference time or evidence of a universal threshold.

### A Worked Example

Consider shifting a note upward in a piano passage with paired context. Write the new pitch into the target MIDI for the middle, keep the recordings and aligned context on both sides, and hide the target region's clean mel input. The frame-aligned backbone sees the new pitch where that note should start. Under Tail-Drop, guidance helps form the performance structure early, and the dropped-condition field refines it late. For local editing with paired or mixed prompts, inference also regenerates 1 second after the edited region so lingering sustain from the original notes does not interfere with the suffix; with a style prompt, this extra window is 0 seconds.

### Loss & Training

The path from Gaussian noise $x_0$ to clean mel $x_1$ is the linear interpolation $x_t=(1-t)x_0+tx_1$; the ground-truth path velocity is $x_1-x_0$.

$$
v_\theta(x_t,t,c)=\frac{\hat{x}_{1,\theta}-x_t}{1-t},\qquad t<1.
$$

Here $c$ is the condition and $\hat{x}_{1,\theta}$ is the predicted clean endpoint. Squared velocity error is computed only within the target region, so the visible context receives no reconstruction supervision. The preliminaries introduce flow matching with uniform time sampling, whereas Appendix D specifies logit-normal sampling in the implementation. Stage 1 runs for up to 400,000 steps; Stages 2 and 3 run for up to 9,000 steps each on a 400-hour subset selected for audio quality (Appendix Table 12).

## Key Experimental Results

### Main Results

P-MUSE-eval takes 100 target MIDI–audio pairs each for piano, guitar, bass, and drums. Each pair yields 1 generation case and 5 editing cases (note addition, deletion, pitch shift, velocity scaling, and timing perturbation), giving 2,400 cases per prompt setting. The split holds out timbre identities, not entire instrument families. Appendix C also excludes overlapping source MIDI intervals but does not claim complete composition- or performer-level separation. The training dataset spans approximately 10,442 hours and 216 timbres.

Fréchet Audio Distance (FAD) compares distributions of VGGish audio features (lower is better). Timbre similarity compares the generated passage against the original prompt (higher is better). Onset F1 is the harmonic mean of precision and recall over events matched by pitch and by onset within 50 ms. The protocol compares YourMT3 transcriptions of both generated and ground-truth audio, rather than matching directly against source MIDI. Editing FAD also includes 1 second of context on each side. The uncertainty terms below for timbre similarity and onset F1 are 95% bootstrap confidence-interval half-widths.

| Matched generation group (Table 2) | Model | FAD ↓ | Timbre similarity (%) ↑ | Onset F1 (%) ↑ |
|---|---|---:|---:|---:|
| Paired · Piano | P-MUSE | 1.238 | 92.8 ± 0.8 | 69.9 ± 3.0 |
| Paired · Piano | MIDI-VALLE | 7.655 | 84.3 ± 1.4 | 54.9 ± 2.8 |
| Style · Bass | P-MUSE | 0.560 | 93.3 ± 0.8 | 73.6 ± 4.2 |
| Style · Bass | CTD | 4.031 | 80.9 ± 1.7 | 50.5 ± 4.8 |
| Style · Bass | TokenSynth | 1.789 | 85.6 ± 1.5 | 38.1 ± 4.3 |

For paired-prompt piano generation, P-MUSE reduces FAD from MIDI-VALLE's 7.655 to 1.238 and raises onset F1 from 54.9% to 69.9%. P-MUSE also leads across all three metrics in the style-prompt guitar and piano groups in Table 2, but scores across prompt modes or instruments are not matched comparisons. There are no external baselines for drums, mixed prompting, or local editing; Table 3 tests whether the same model works under these settings.

### Ablation Study

| CFG active interval for paired generation (Table 8) | FAD ↓ | Timbre similarity (%) ↑ | Onset F1 (%) ↑ |
|---|---:|---:|---:|
| Full | 0.602 | 94.1 ± 0.4 | 74.8 ± 1.9 |
| $[0.00,0.60]$ | 0.516 | 93.7 ± 0.4 | 76.0 ± 1.8 |
| $[0.00,0.80]$ | 0.541 | 93.9 ± 0.4 | 75.4 ± 1.8 |
| $[0.00,0.92]$ | 0.523 | 94.0 ± 0.4 | 75.2 ± 1.8 |
| $[0.04,1.00]$ | 0.717 | 92.4 ± 0.5 | 71.9 ± 1.9 |
| $[0.08,1.00]$ | 1.499 | 90.6 ± 0.6 | 68.9 ± 2.1 |

Ending guidance early does not improve every metric. Stopping at 0.60 gives the best FAD and onset F1 in this group, but the timbre similarity point estimate is 0.4 percentage points lower than with full guidance. Appendix Tables 14–15 cover other prompts and tasks. For style-prompt generation, stopping at 0.60 gives a lower FAD of 0.468, but onset F1 is higher when stopping at 0.80 (73.8% vs. 72.9%). Main Table 3 and Appendix Table 15 report different onset F1 interval half-widths for style generation with full guidance (2.0 and 1.9 percentage points, respectively), though both give the same point estimate of 73.0%.

### Key Findings

- **The curriculum changes the trade-off rather than lifting every metric.** For style generation its FAD is lower than when Stage 2 is skipped (0.558 vs. 0.717). For mixed generation, direct training yields a lower FAD than the full curriculum (0.650 vs. 0.668) but lower onset F1 (73.6% vs. 74.2%, Table 7). The curriculum also does not lead on every editing metric (Appendix Table 13).
- **Mixed prompting helps more clearly under an information bottleneck.** When the paired reference is truncated to at most 3 seconds and a separate style reference is supplied, mixed prompting reaches an FAD of 0.592, lower than paired-only at 0.679 or style-only at 0.641 (Table 4). This does not imply mixed prompting always wins at other reference lengths.
- **Listener scores complement measurements at edit boundaries.** Ten listeners used a 1–5 scale. Paired editing received 4.450 for transition smoothness, but the editing setup has no baseline, so this is not a relative gain (Tables 5–6). Early-only guidance also improves some metrics on F5-TTS (Table 9), a separate transcription-to-audio test.

## Highlights & Insights

- Training explicitly on missing prompt MIDI is more convincing than simply deleting a field from a paired model at inference time. Dropping only reference MIDI separates the roles of the condition that specifies timbre and the one that specifies the notes to play.
- Audio editing should be evaluated on both sides of the splice, not just within the regenerated region. Context-aware editing FAD and listener ratings of coherence and transition smoothness provide complementary rather than interchangeable evidence.
- The sampling ablation separates removing early guidance from removing late guidance. In the evaluated models, this suggests timing deserves more attention than merely reducing the number of guidance calls.

## Limitations & Future Work

- The authors note that no explicit holistic consistency loss is used for local editing, and technique and dynamics can sound mechanical in complex passages. Targeted tests for envelope and decay behavior at boundaries could locate discontinuities before adding another loss.
- Despite the large dataset, synthetic rendering remains important; holding out timbres does not establish generalization to real recordings. Appendix C first says paired and style benchmarks differ only in whether prompt MIDI is loaded, but later describes different prompt-audio sources. Differences across the ordinary prompt settings should therefore not all be attributed to MIDI availability.
- The baselines differ in capacity, training data, and how data volume is counted (Appendix Table 17), so the main comparison is not a compute-matched architecture ablation. The useful Tail-Drop interval also depends on the model and data; new tasks should check audio quality, event following, and timbre rather than optimizing FAD alone.

## Related Work & Insights

- **vs MIDI-VALLE**: Both use paired prompting, but MIDI-VALLE renders piano with a neural codec language model. P-MUSE infills audio in continuous mel space and also supports missing reference MIDI and local edits. Their most direct comparison is paired piano generation.
- **vs CTD / TokenSynth**: Both accept audio-only style references. CTD uses disentangled representations to guide diffusion, while TokenSynth combines CLAP conditioning and REMI sequences for autoregressive synthesis. P-MUSE lets the same model also exploit known reference notes and frame-level alignment.
- The [project demos](https://p-muse.github.io/) and [P-MUSE-eval dataset](https://huggingface.co/datasets/FEAfeatherTHER/P-MUSE-eval) show example outputs and document the evaluation scope.

## Rating

- Novelty: 4/5. Optional prompt MIDI, local infilling, and guidance scheduling each serve a distinct purpose in the same system.
- Experimental Thoroughness: 4/5. The paper includes objective metrics, listening tests, and two kinds of ablations, but lacks external comparisons for drums and editing.
- Writing Quality: 4/5. The architecture figure and training settings make the method easy to trace, though some evaluation claims require reading the appendix closely.
- Value: 4/5. It is directly useful for generating and locally editing individual instrument tracks; generalization to real recordings remains open.

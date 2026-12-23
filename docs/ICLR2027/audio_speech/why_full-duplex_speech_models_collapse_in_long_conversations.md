---
title: >-
  [Paper Note] Why Full-Duplex Speech Models Collapse in Long Conversations
description: >-
  [ICLR 2027][Audio & Speech][Full-Duplex Speech Models] Introduces FD-LHB to expose long-horizon collapse in full-duplex speech models, diagnoses Initialization-Anchor Eviction and self-reinforcing repetition, and applies training-free IAP and DRP to cut gibberish from 100% to 0% in real time.
tags:
  - ICLR 2027
  - Audio & Speech
  - Full-Duplex Speech Models
  - Long-Horizon Collapse
  - KV Cache
  - Attention Sink
  - Repetition Penalty
date: 2026-12-19
content_hash: 6ee610ca7897fc7b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/audio_speech/why_full-duplex_speech_models_collapse_in_long_conversations/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/audio_speech/why_full-duplex_speech_models_collapse_in_long_conversations/) for clean math rendering, diagrams, and cross-venue search.

# Why Full-Duplex Speech Models Collapse in Long Conversations

**Conference**: ICLR 2027  
**arXiv**: [2610.32349](https://arxiv.org/abs/2610.32349)  
**OpenReview**: [https://openreview.net/forum?id=SbI8ap4e6o](https://openreview.net/forum?id=SbI8ap4e6o)  
**Area**: Audio & Speech  
**Keywords**: Full-Duplex Speech Models, Long-Horizon Collapse, KV Cache, Attention Sink, Repetition Penalty  
**Web**: [https://en.papernotes.org/ICLR2027/audio_speech/why_full-duplex_speech_models_collapse_in_long_conversations/](https://en.papernotes.org/ICLR2027/audio_speech/why_full-duplex_speech_models_collapse_in_long_conversations/)  

## TL;DR
This paper introduces the Full-Duplex Long-Horizon Benchmark (FD-LHB) to reveal that five recent full-duplex speech models fail via repetition, prolonged silence, or gibberish over tens of minutes, diagnoses Initialization-Anchor Eviction and self-reinforcing repetition in sliding-window models, and validates two training-free fixes (IAP and DRP) that cut 60-minute gibberish from 100% to 0% while remaining faster than real time.

## Background & Motivation
Full-duplex speech models such as Moshi, PersonaPlex, Raon-SpeechChat, BayLing-Duplex, and Lychee-FD listen and speak concurrently, enabling natural interruptions, overlapping speech, and conversational backchannels like "yeah" or "uh-huh." Unlike text LLMs or half-duplex voice pipelines, however, full-duplex models continuously emit tokens at a fixed frame rate (e.g., 12.5 Hz) even while listening. Their context rapidly fills with silence placeholders and recurring backchannels, and every generated frame immediately feeds back into subsequent inference steps. Yet existing benchmarks such as Full-Duplex-Bench, FD-Bench, and MTR-DuplexBench only test single turns or a few conversational rounds, leaving long-horizon stability largely unexamined.

Existing full-duplex models manage conversational history under two paradigms: growing-context architectures retain the full interaction until hitting a hard context limit (typically 5 to 17.5 minutes), whereas sliding-window architectures maintain a fixed-size cache (such as 3,000 frames, or 4 minutes) and evict the oldest entries via FIFO to run indefinitely. Systematic testing over tens of minutes shows that neither paradigm sustains coherent dialogue. Growing-context models frequently degrade before exhausting their context budget, while sliding-window models never run out of memory yet reliably collapse into repetition loops, extended silence, and eventually uninterpretable gibberish.

Rather than stopping at behavioral observation, this work pairs a controlled-and-interactive long-horizon benchmark with targeted causal diagnostics on two sliding-window models (Moshi and PersonaPlex) and verifies the diagnosis through lightweight inference-time interventions. **Core idea: gibberish and silence in sliding-window full-duplex models stem from evicting the first KV entry (the initialization anchor that acts as an attention sink under empty-cache chunk training), while repetition is driven by self-reinforcement from recent outputs; pinning only the first KV entry with single-slot RoPE increments (IAP) alongside a mass-preserving, silence-guarded Duplex Repetition Penalty (DRP) eliminates most long-horizon collapse without retraining and while running in real time (RTF < 1).**

## Method

### Overall Architecture
The study connects three stages: long-horizon benchmarking, causal mechanism diagnosis, and training-free inference intervention. First, FD-LHB evaluates five full-duplex models across controlled 60-minute replays and 20-minute interactive sessions with an LLM spoken partner to track the onset of repetition, prolonged silence, and gibberish. Second, controlled sweeps over attention-window size, single-entry KV retention, positional indexing, and forced word insertion isolate the distinct causes of collapse in sliding-window models. Third, IAP and DRP are applied jointly at inference time: IAP modifies KV-cache eviction and positional rotation across all layers, while DRP adjusts the assistant's text-stream logits before temperature sampling, preserving real-time throughput under fixed memory.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Long-Horizon Audio Stream<br/>(CANDOR Replay / LLM Live Partner)"] --> B["Dual-Track Benchmark FD-LHB<br/>Track Repetition / Silence / Gibberish Onset"]
    B --> C["Causal Collapse Diagnosis<br/>Window Sweep · Slot Pinning · Word Insertion"]
    C -->|Anchor eviction drives gibberish & silence| D["Initialization-Anchor Pinning (IAP)<br/>Pin First KV Slot & Increment Single RoPE Index"]
    C -->|Recent outputs reinforce repetition| E["Duplex Repetition Penalty (DRP)<br/>Mass-Preserving Penalty + PAD Safeguard"]
    D --> F["Real-Time Stable Long Conversation<br/>(60-min Replay / 20-min Interaction, RTF < 1)"]
    E --> F
```

### Key Designs

**1. Dual-Track Benchmark FD-LHB: Quantifying Collapse Onsets and Sustained Dialogue Quality**

Short multi-round benchmarks cannot expose degradation that emerges after multiple cache turnovers, and neither fixed replay nor live interaction alone is sufficient. FD-LHB therefore combines two complementary tracks. `FD-LHB-CANDOR` takes the 40 longest natural human conversations from the CANDOR corpus after stripping the first three greeting turns (durations 55.5 to 92.6 minutes, mean 67.4 minutes), extracts the more active speaker channel as a fixed 16-kHz mono input, and evaluates models for up to 60 minutes under identical acoustic stimuli. `FD-LHB-LLM` closes the loop with an adaptive spoken partner: Gemini-2.5-Flash generates 1-2 casual sentences conditioned on the last 16 turns, a local `facebook/mms-tts-eng` VITS model synthesizes 16-kHz speech, and each model runs 40 live sessions of up to 20 minutes across 10 everyday topics.

To pinpoint when each failure begins, FD-LHB defines explicit onset metrics. Repetition is measured over rolling 32-word windows (stride 16 words, at most 30 s) using word-level `Seq-Rep-4` ($1 - \#\text{unique word 4-grams} / \#\text{word 4-grams}$), triggering onset at the first of two consecutive windows with score $\ge 0.30$. Prolonged silence segments each run into 1-minute bins, labels bins with fewer than three spoken words as silent, and marks onset at the first of two consecutive silent bins. Gibberish is judged per speaking bin by Gemini-2.5-Flash (temperature 0) for cross-model benchmarking, complemented in mechanism analyses by next-text-token predictive entropy $H_t = -\sum_i p_t(i)\log p_t(i)$ because external-LM perplexity assigns deceptively low scores to repetitive word salad. A blinded listening study with eight human raters confirms 90% agreement with the human majority (Cohen's $\kappa = 0.80$, precision 1.00). Gemini also rates each speaking bin on 1-5 Coherence and Context scales, with silent bins assigned a score of 1 so silence cannot inflate averages.

**2. Causal Collapse Diagnosis: Linking Gibberish to Anchor Eviction and Repetition to Self-Reinforcement**

Both Moshi and PersonaPlex rely on a 3,000-frame (4-minute) sliding-window cache, yet training chunks start from an empty cache so every training sequence contains an initialization anchor (the first KV entry computed without prior cached context). During continual inference, the cache is never reset and FIFO eviction eventually drops this anchor. Four controlled experiments establish this mismatch as the cause of silence and gibberish. First, sweeping the attention-window length $W$ shows that silence onset scales as $(1.63 \pm 0.49)W$ and gibberish onset scales as $(2.70 \pm 0.20)W$ under conversational audio; even with silence-only input, gibberish still scales as $(2.54 \pm 0.19)W$, whereas repetition shows no consistent dependence on $W$. Second, retaining a single early KV entry among positions 1, 2, 3, 4, 5, 9, 17, $L/4$, $L/2$, or $3L/4$ reveals that only the 1st entry prevents gibberish across all 30 runs, while pinning additional prefix entries ($P \ge 1$) yields no further gain. Third, shifting all position indices by $10^5$ or re-indexing the visible cache to $0 \dots L-1$ leaves high-entropy collapse unchanged ($12.1 \pm 1.1$ min), whereas replaying the same 90-second clip after a fresh start versus a long conversation raises predictive entropy from $0.28 \pm 0.04$ to $7.76 \pm 0.35$. Fourth, attention tracking on PersonaPlex shows the pinned first entry absorbs ~32% of attention during the first window and rises above 60% after the 4-minute turnover, functioning as an attention sink.

Because repetition does not track cache turnover, the authors test whether recent outputs self-reinforce. Word-frequency analysis shows repetition loops are dominated by short frequent words (`of`, `then`, `you`) and backchannels (`yeah`, `okay`), with each run's dominant word rising steadily even before crossing the repetition threshold. Force-inserting an unseen word (`purple`) $d \in \{0, 1, 2, 4, 8, 16, 32\}$ times into 20 pre-repetition contexts causes spontaneous recurrence over the following 20 seconds to rise monotonically with dose, reaching 28.4% in PersonaPlex at $d = 32$.

**3. Initialization-Anchor Pinning (IAP): Single-Slot Retention with Incremental RoPE Updates**

Since preserving the first KV entry alone suffices to prevent gibberish in every tested run, IAP pins only that single entry ($P = 1$) in every layer while letting the remaining $L - 1$ slots follow standard FIFO replacement. Cache capacity stays fixed at $L$ with zero retraining and negligible memory change; once full, each incoming frame evicts the oldest entry immediately following the anchor.

The key efficiency mechanism lies in RoPE maintenance. Leaving the pinned anchor at position 0 causes its relative distance to new queries to grow outside the training range, whereas re-indexing all $L$ cached entries every step (as in StreamingLLM) pushes PersonaPlex's real-time factor (RTF) to 1.03, breaking real-time operation. IAP instead stores the pinned key before RoPE is applied and increments only the anchor's position index by one each time the window slides, re-applying RoPE to that single slot so it remains contiguous with the oldest active frame. Updating one slot instead of the entire cache preserves attention-sink stability while keeping inference comfortably faster than real time.

**4. Duplex Repetition Penalty (DRP): Mass-Preserving Logit Adjustment and Silence Safeguard**

Applying standard text repetition penalties directly to full-duplex speech models backfires because the text vocabulary includes not only lexical tokens $\mathcal{V}$ but also `PAD` and `EPAD` control tokens governing listening and turn-taking. Penalizing recently generated words lowers total lexical probability mass, indirectly boosting `PAD` and driving the model into prolonged silence. DRP modifies only the assistant's text logits (before temperature scaling and top-$k$ filtering, leaving audio streams untouched). It applies the CTRL repetition penalty $R_\rho(z_{t,i})$ over the set $\mathcal{H}_t$ of tokens appearing in the last $N = 512$ lexical tokens (dividing positive logits by $\rho$ and multiplying negative logits by $\rho$, with $\rho = 1.5$ for Moshi and $\rho = 1.3$ for PersonaPlex, excluding `PAD`/`EPAD`), and then adds a uniform offset $c_t$ to all lexical tokens in $\mathcal{V}$ so total lexical probability after temperature $T_t$ remains unchanged:

$$c_t = T_t \log \frac{\sum_{j \in \mathcal{V}} \exp(z_{t,j} / T_t)}{\sum_{j \in \mathcal{V}} \exp(R_\rho(z_{t,j}) / T_t)}$$

Probability shifted away from recently used words therefore redistributes to other lexical tokens rather than leaking into `PAD` or `EPAD`. Because repetition penalties can still occasionally impede resumption after extended pauses, DRP adds a prolonged-PAD safeguard: when consecutive `PAD` frames $r_t$ reach $r_0 = 375$ (30 s) and voice activity detection (VAD) indicates the user is quiet ($q_t = 1$), DRP subtracts a linearly ramping penalty from the `PAD` logit over $\tau_{\mathrm{ramp}} = 125$ frames (10 s) up to $b_{\max} = 3.0$:

$$b_t = q_t b_{\max} \operatorname{clip}\!\left(\frac{r_t - r_0 + 1}{\tau_{\mathrm{ramp}}}, 0, 1\right)$$

The safeguard turns off whenever the user speaks ($q_t = 0$) and resets immediately upon emitting `EPAD` or any lexical token, gently discouraging dead air without forcing specific words.

## Key Experimental Results

### Main Results
Table 1 summarizes failure incidence and mean onset times (in minutes; NR = not reached) across 40 runs per condition on `FD-LHB-CANDOR` (up to 60 min) and `FD-LHB-LLM` (up to 20 min). Growing-context runs hitting capacity are right-censored; exact McNemar tests confirm all six replay comparisons for IAP+DRP across Moshi and PersonaPlex are significant under Bonferroni correction ($p < 0.05/6$).

| Track | Model & Method | Repetition (Onset) | Prolonged Silence (Onset) | Gibberish (Onset) | Context Horizon |
|---|---|---|---|---|---|
| Replay (60 min) | Raon-SpeechChat | 0/40 (NR) | 14/40 ($3.2\pm1.1$) | 1/40 (3.0) | ~5 min cap |
| Replay (60 min) | BayLing-Duplex | 22/40 ($2.2\pm1.6$) | 40/40 ($6.8\pm1.4$) | 36/40 ($4.2\pm1.2$) | ~17.5 min cap |
| Replay (60 min) | Lychee-FD | 15/40 ($2.4\pm2.2$) | 0/40 (NR) | 12/40 ($5.2\pm3.4$) | ~10.9 min cap |
| Replay (60 min) | Moshi (Baseline) | 26/40 / 65% ($19.6\pm7.5$) | 40/40 / 100% ($9.0\pm0.8$) | 40/40 / 100% ($13.3\pm0.9$) | 4 min sliding |
| Replay (60 min) | Moshi + IAP+DRP | **0/40 / 0% (NR)** | **3/40 / 7.5% ($30.3\pm16.0$)** | **0/40 / 0% (NR)** | 4 min sliding |
| Replay (60 min) | PersonaPlex (Baseline) | 36/40 / 90% ($10.3\pm7.1$) | 34/40 / 85% ($8.2\pm1.3$) | 40/40 / 100% ($12.9\pm3.1$) | 4 min sliding |
| Replay (60 min) | PersonaPlex + IAP+DRP | **1/40 / 2.5% (25.6)** | **19/40 / 47.5% ($31.6\pm15.1$)** | **0/40 / 0% (NR)** | 94.7% resume within 1 min |
| Interaction (20 min) | Moshi (Baseline) | 5/40 ($10.0\pm6.1$) | 28/40 / 70% ($9.5\pm0.5$) | 40/40 / 100% ($12.2\pm0.8$) | 4 min sliding |
| Interaction (20 min) | Moshi + IAP+DRP | **0/40 (NR)** | **0/40 (NR)** | **2/40 / 5% ($17.5\pm0.7$)** | 4 min sliding |
| Interaction (20 min) | PersonaPlex (Baseline) | 35/40 ($7.1\pm4.6$) | 35/40 / 87.5% ($7.6\pm1.6$) | 39/40 / 97.5% ($11.8\pm2.0$) | 4 min sliding |
| Interaction (20 min) | PersonaPlex + IAP+DRP | **2/40 / 5% ($16.9\pm3.1$)** | **4/40 / 10% ($14.8\pm2.5$)** | **0/40 / 0% (NR)** | 4 min sliding |

Real-time inference cost on PersonaPlex (single NVIDIA RTX A6000, bfloat16, full 3,000-entry cache; RTF $< 1$ means faster than real time):

| Method | Gibberish-Free $\uparrow$ | Total Latency (ms/frame) $\downarrow$ | RTF $\downarrow$ | Overhead vs. FIFO |
|---|---|---|---|---|
| Baseline (FIFO) | 0/40 | $47.653\pm0.163$ | $0.5957\pm0.0020$ | -- |
| StreamingLLM-style ($P=4$, full re-index) | 40/40 | $82.583\pm0.229$ | $1.0323\pm0.0029$ | +73.3% (non-real-time) |
| DRP only | -- | $48.944\pm0.138$ | $0.6118\pm0.0017$ | +2.7% |
| IAP only ($P=1$, single-slot update) | -- | $59.083\pm0.598$ | $0.7385\pm0.0075$ | +24.0% |
| Ours (IAP + DRP) | **40/40** | **$60.198\pm0.185$** | **$0.7525\pm0.0023$** | **+26.3% (real-time)** |

### Ablation Study
Component ablation on 40 matched 60-minute Moshi CANDOR replays (Table 3) and DRP internal-design / alternative-control ablation on 40 matched 20-minute PersonaPlex replays with IAP enabled (Table 4):

| Config (Moshi 60-min Replay) | Repetition $\downarrow$ | Prolonged Silence $\downarrow$ | Gibberish $\downarrow$ | Note |
|---|---|---|---|---|
| Baseline | 26/40 | 40/40 | 40/40 | All three collapse modes pervasive |
| IAP only | 4/40 | 13/40 | 0/40 | Eliminates gibberish; cuts silence and partial repetition |
| DRP only | 0/40 | 37/40 | 40/40 | Eliminates repetition but cannot prevent anchor-loss collapse |
| IAP + DRP | **0/40** | **3/40** | **0/40** | Complementary; only combination suppressing all three failures |

| Config (PersonaPlex 20-min Replay + IAP) | Repetition $\downarrow$ | Prolonged Silence $\downarrow$ | Output (words/min) | Note |
|---|---|---|---|---|
| IAP only | 34/40 | 4/40 | 158.7 | Loops inflate output rate (early normal rate is 82.8) |
| IAP + Standard CTRL RP | 5/40 | 21/40 | 126.9 | Probability leaks to `PAD`, spiking silence to 21/40 |
| IAP + Mass-Preserving RP | 2/40 | 13/40 | 69.3 | Mass preservation cuts silence from 21 to 13 |
| IAP + LZ / Bayesian Penalty | 31/40 / 0/40 | 10/40 / 7/40 | 141.2 / 220.2 | LZ leaves repetition; Bayesian triples speech rate and needs prior |
| IAP + DRP (Full) | **0/40** | **5/40** | **76.8** | Zero repetition, low silence, normal speaking rate |

### Key Findings
- **IAP and DRP play complementary, non-interchangeable roles**: On Moshi, IAP alone reduces gibberish from 40/40 to 0/40, silence from 40/40 to 13/40, and repetition from 26/40 to 4/40 (indicating anchor eviction also partially contributes to repetition). DRP alone clears repetition to 0/40 yet leaves gibberish at 40/40; only IAP+DRP keeps Gemini Coherence and Context ratings steady across the entire 60-minute horizon.
- **Baseline silence heralds gibberish, whereas post-intervention silence is mostly brief**: Resumption analysis (Table 11) shows baseline Moshi and PersonaPlex take a median of 95.3 s and 53.6 s to speak again after a 2-minute silence and then inevitably enter gibberish. Under IAP+DRP, 18 of the 19 affected PersonaPlex runs (94.7%) resume within a minute (median 26.6 s), 5-minute silences fall from 7/40 to 1/40, and zero runs produce gibberish.
- **DRP introduces an early-conversation naturalness trade-off**: A blinded A/B study of 15 Prolific listeners across 37 Moshi pairs finds near-neutral overall preference (0.47-0.53), but early clips (around 2 min) favor IAP alone (0.38 intelligibility, 0.31 context) because DRP penalizes natural reuse of topic words and backchannels, while middle and late phases (10 and 18 min) shift toward IAP+DRP (0.60 naturalness in the middle phase) once loops begin forming.
- **Audio-side validation and cross-model generality**: Loudness-based silence detection (-45 dBFS) matches word-count silence closely (AUROC 0.983), and Whisper small.en / large-v3 transcriptions confirm that IAP+DRP sharply reduces audible repetition (e.g., PersonaPlex drops from 40/40 to 5/40 and 3/40). Exploratory tests on nine additional speech models (including mini-omni, Qwen2.5-Omni, and Kimi-Audio) show seven also fall into repetition on long inputs, highlighting long-horizon instability as a broad field-wide issue.

## Highlights & Insights
- **Exposing external-LM perplexity as a broken gibberish detector**: The paper demonstrates that GPT-2, Llama-3.1-8B, and Mistral-7B assign lower perplexity (3.1-5.2) to degenerate word-salad fragments (`of of of`, `a a a`) than to fluent dialogue (36.8-86.0), motivating predictive entropy plus human-validated LLM judges as a far more reliable protocol for long-form speech evaluation.
- **Bringing attention sinks into real-time speech via single-slot RoPE updates**: Rather than re-indexing the entire cache every frame like StreamingLLM (RTF 1.03), proving that $P = 1$ suffices and caching the unrotated anchor key so only one slot is re-rotated per step cuts overhead from +73.3% to +26.3% (RTF 0.75), turning a theoretical insight into a deployable real-time fix.
- **Mass-preserving repetition control for mixed lexical/control vocabularies**: Standard text repetition penalties inadvertently boost `PAD`/`EPAD` tokens and induce silence; locking total lexical probability mass via the analytical offset $c_t$ cleanly generalizes to any streaming multimodal model that multiplexes content tokens with silence, action, or tool-control tokens in a shared softmax.

## Limitations & Future Work
- **Growing-context collapse remains undiagnosed**: BayLing-Duplex and Lychee-FD degrade well before hitting their context caps without ever evicting KV entries, so IAP does not apply to them and the mechanism behind their premature collapse remains an open question.
- **Early-turn naturalness penalty and residual PersonaPlex silences**: Applying DRP uniformly over the last $N = 512$ lexical tokens penalizes benign backchannels and recurring topic words early in a conversation, and 19/40 PersonaPlex replays still experience a 2-minute pause; adaptive triggering (e.g., activating DRP only when online repetition rises) or exempting function/backchannel tokens are clear next steps.
- **Training-time fixes are needed for a root cure**: IAP and DRP are inference-time remedies that work around the mismatch between empty-cache chunked training and continual inference; stateful cross-chunk training or sink-free attention architectures could eliminate fragility to anchor eviction altogether.

## Related Work & Insights
- **vs StreamingLLM (Xiao et al., 2024b)**: StreamingLLM pins the first four attention-sink tokens in text LLMs and re-indexes the full cache at every step; this work shows that full-duplex speech models need only the single first KV entry ($P = 1$) and replaces full-cache re-indexing with single-slot RoPE updates to stay faster than real time.
- **vs Short-Horizon Duplex Benchmarks (Full-Duplex-Bench / FD-Bench / MTR-DuplexBench)**: Prior benchmarks evaluate turn-taking, overlap, and interruption handling over a few rounds; FD-LHB extends evaluation to 20-60 minutes, exposing severe collapse modes invisible to short tests.
- **vs General Repetition Penalties (CTRL / LZ Penalty / Bayesian Penalty)**: Standard text penalties ignore full-duplex `PAD`/`EPAD` control tokens, causing either silence spikes (CTRL: 21/40 silent runs), weak suppression (LZ: 31/40 repetitive runs), or runaway verbosity (Bayesian: 220.2 words/min); DRP's mass preservation and VAD-gated silence safeguard achieve the best trade-off without extra priors or compressor state.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic benchmark, causal diagnosis, and real-time training-free fix for long-horizon collapse in full-duplex speech models.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Combines dual-track 40-run evaluations across five models, controlled causal sweeps, audio-side verification, human listening studies, and GPU RTF profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, disciplined progression from failure characterization to hypothesis testing, minimal intervention, and candid limitation analysis.
- Value: ⭐⭐⭐⭐⭐ Immediately actionable for deploying existing sliding-window full-duplex models and essential for guiding future long-horizon speech architectures.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] MTR-DuplexBench: Towards a Comprehensive Evaluation of Multi-Round Conversations for Full-Duplex Speech Language Models](../../ACL2026/audio_speech/mtr-duplexbench_towards_a_comprehensive_evaluation_of_multi-round_conversations_.md)
- [\[ICML 2026\] MoshiRAG: Asynchronous Knowledge Retrieval for Full-Duplex Speech Language Models](../../ICML2026/audio_speech/moshirag_asynchronous_knowledge_retrieval_for_full-duplex_speech_language_models.md)
- [\[ICLR 2027\] Phonological Interference in Multilingual Speech Models](phonological_interference_in_multilingual_speech_models.md)
- [\[NeurIPS 2026\] Decoupling Conversational Dynamics in Full-Duplex Spoken Models through Reinforcement Learning](../../NeurIPS2026/audio_speech/decoupling_conversational_dynamics_in_full-duplex_spoken_models_through_reinforc.md)
- [\[ICLR 2027\] MuLA-Bench: A Multilingual Long-Form Audio Understanding Benchmark via Multi-Tier Auditing](mula-bench_a_multilingual_long-form_audio_understanding_benchmark_via_multi-tier.md)

</div>

<!-- RELATED:END -->

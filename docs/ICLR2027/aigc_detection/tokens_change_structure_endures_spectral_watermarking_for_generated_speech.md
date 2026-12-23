---
title: >-
  [Paper Note] Tokens Change, Structure Endures: Spectral Watermarking for Generated Speech
description: >-
  [ICLR 2027][AIGC Detection][Speech Watermarking] Redwing builds a smooth graph Laplacian spectral basis from neural codec retokenization substitutions and jointly solves amplitude-bounded embedding and detection functions, boosting 8-pass Mimi resynthesis TPR on Moshi from 8.3% (KGW) to 80.7% at 1% FPR.
tags:
  - ICLR 2027
  - AIGC Detection
  - Speech Watermarking
  - Audio Provenance
  - Spectral Graph Basis
  - Neural Audio Codecs
date: 2026-12-19
content_hash: 4647a95d466b204d
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/aigc_detection/tokens_change_structure_endures_spectral_watermarking_for_generated_speech/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/aigc_detection/tokens_change_structure_endures_spectral_watermarking_for_generated_speech/) for clean math rendering, diagrams, and cross-venue search.

# Tokens Change, Structure Endures: Spectral Watermarking for Generated Speech

**Conference**: ICLR 2027  
**arXiv**: [2609.33774](https://arxiv.org/abs/2609.33774)  
**OpenReview**: [https://openreview.net/forum?id=XhaJ9V3HhQ](https://openreview.net/forum?id=XhaJ9V3HhQ)  
**Area**: AIGC Detection  
**Keywords**: speech watermarking, generated audio provenance, graph Laplacian spectral basis, neural audio codecs, retokenization robustness  
**Web**: [https://en.papernotes.org/ICLR2027/aigc_detection/tokens_change_structure_endures_spectral_watermarking_for_generated_speech/](https://en.papernotes.org/ICLR2027/aigc_detection/tokens_change_structure_endures_spectral_watermarking_for_generated_speech/)  

## TL;DR
Redwing is a training-free generation-time watermark for speech language models that constructs a smooth spectral basis from codec retokenization substitution graphs and jointly optimizes decoupled, amplitude-bounded embedding and detection functions, raising Moshi's detection TPR after eight Mimi resynthesis passes from 8.3% (KGW) to 80.7% at a calibrated 1% FPR.

## Background & Motivation
Modern speech language models such as Moshi, CosyVoice3, and MOSS-TTS can hold real-time full-duplex spoken conversations and synthesize arbitrary voices, creating urgent provenance risks around impersonation and fabricated recordings. Most audio watermarking schemes operate post-hoc (e.g., WavMark, AudioSeal, Timbre, SilentCipher, CRAW) by training neural encoder-detector pairs directly on waveforms. While these methods withstand high-fidelity compression such as 64 kbps MP3, repeated resynthesis through low-bitrate neural codecs (e.g., Mimi, EnCodec, SNAC) wipes out almost all post-hoc watermarks because the neural decoder reconstructs waveforms from compact discrete codes. Token-level generation-time watermarks like KGW offer a training-free alternative that biases token logits with a secret key during sampling, placing the signal directly inside the discrete codec tokens that neural codecs are built to represent.

Directly transferring text token-level watermarks to speech, however, runs into a fundamental bottleneck: text detectors read the exact tokens sampled by the language model, whereas speech detectors receive only a waveform and must re-encode it back into discrete tokens (retokenization). Even without any external attack, a single decode-and-re-encode round trip alters a substantial fraction of token identities, and repeated resynthesis compounds this drift pass after pass. Green-list schemes like KGW rely on exact token identity and therefore shed signal whenever a token is substituted; even WMAR, which fine-tunes the codec to preserve more tokens, still collapses under eight Mimi passes while degrading unwatermarked audio quality via its modified decoder.

This paper reframes retokenization from unstructured noise into an exploitable transition structure: neural codecs rarely substitute tokens uniformly at random, instead mapping a token mostly to a few acoustically similar neighbors. **Core idea: count codec round-trip token substitutions on an independent speech corpus to build a self-loop-free substitution graph, extract the smallest nontrivial eigenvectors of its normalized graph Laplacian as a smooth spectral basis so mutually substitutable tokens share similar values, and jointly solve amplitude-bounded, decoupled embedding and detection functions in this basis to maximize surviving detection signal per unit KL distortion and null noise without modifying the speech model or codec.**

## Method

### Overall Architecture
At each frame $t$ and codec stream $s \in \mathcal{S}$, a speech language model emits a discrete token $X_{s,t} \in \{1,\dots,V\}$, which is decoded into a waveform and later re-encoded by the detector into recovered tokens $Y_{s,t}$. Redwing leaves both the language model and codec frozen, and offline constructs a pair of real-valued functions per watermarked stream: an embedding function $g_s \in \mathbb{R}^V$ and a separate detection function $h_s \in \mathbb{R}^V$. During generation, a secret key produces pseudorandom signs $b_{s,t} \in \{-1, +1\}$ that shift token logits before temperature scaling as $\ell'_{s,t}(i) = \ell_{s,t}(i) + \delta b_{s,t} g_s(i)$. At detection time, the received audio is re-encoded with the model's native codec, scored with $h_s(Y_{s,t})$, and correlated against the key signs over a small frame-offset window $|\tau| \le 2$ to produce $Z^\star$. The full offline construction and online watermark pipeline is shown below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Independent Speech Corpus<br/>Codec round-trip substitution counts"] --> B["Substitution Graph Spectral Basis<br/>Self-loop-free Laplacian K=16 lowest modes"]
    B --> C["Decoupled Embedding & Detection Optimization<br/>Estimate signal A / cost B / null noise C"]
    C --> D["Pointwise Amplitude Bounds & Alternating SOCP<br/>Solve a, c under |g(i)|, |h(i)| ≤ κ=5"]
    D --> E["Generation-Time Embedding<br/>Shift logits by δ b_s,t g_s(i)"]
    E -->|Waveform & Neural Codec Resynthesis| F["Re-encoding & Offset-Search Detection<br/>Max normalized correlation Z* vs calibrated threshold"]
```

### Key Designs

**1. Substitution Graph Spectral Basis: assigning nearby values to mutually substitutable tokens**

Random green lists assign independent binary labels to vocabulary items, so once retokenization swaps token $i$ for an acoustically similar token $j$, the recovered token falls into the green list only by chance and watermark strength decays rapidly across passes. Redwing instead runs a single encode-decode-re-encode round trip of the target codec on 20 hours of LibriSpeech (5,680 utterances), aligns the original and recovered sequences at the frame level, and tallies the count $N_{ij}$ of frames where token $i$ becomes token $j$. Restricting to support tokens observed at least 50 times, it constructs a symmetric, self-loop-free substitution graph $W_{ij} = \frac{1}{2}(N_{ij} + N_{ji})\mathbf{1}\{i \neq j\}$ and its normalized graph Laplacian $L = I - D^{-1/2} W D^{-1/2}$.

Excluding self-transitions ($i \neq j$) is critical: keeping the diagonal causes high-survival tokens to dominate the normalized adjacency spectrum, collapsing the leading modes into single-token indicators (on Moshi streams 3–8, 11–15 of the top 16 modes localize onto a single token with median participation ratio 1.0–1.2 when self-loops are kept, versus smooth coverage of 70–228 tokens without them). Letting $u_k$ be a unit eigenvector of $L$ with eigenvalue $\lambda_k$, the rescaled basis function $\phi_k = D^{-1/2} u_k$ obeys the smoothness identity:

$$\lambda_k = \frac{1}{2} \sum_{i,j} W_{ij} \big(\phi_k(i) - \phi_k(j)\big)^2$$

After discarding trivial $\lambda = 0$ constant modes, the next $K = 16$ lowest-eigenvalue functions form the basis matrix $\Phi \in \mathbb{R}^{V \times K}$ (set to zero outside the support). Every linear combination in this span has its substitution Dirichlet energy bounded by $\lambda_K$, ensuring that token swaps preserve most of the watermark value across multiple resynthesis passes.

**2. Decoupled Embedding & Detection Optimization: balancing low write distortion against low null noise**

In KGW and HiPT, one random green list serves as both writer and detector, even though the two roles have distinct statistical objectives: the embedding function $g(i) = a^\top \phi(i)$ should perturb the sampling distribution with minimal KL divergence, whereas the detection function $h(i) = c^\top(\phi(i) - \mu_0)$ should extract the signal surviving through the full retokenization channel $P_{ij} = N_{ij} / \sum_k N_{ik}$ (which retains diagonal self-transitions) while minimizing score variance on unwatermarked speech $H_0$. Redwing estimates three $K \times K$ matrices from separate unwatermarked generations: surviving signal covariance $A = \mathbb{E}_t[\operatorname{Cov}_{X \sim p_t}(\phi(X), (P\phi)(X))]$, write-cost covariance $B = \mathbb{E}_t[\operatorname{Cov}_{X \sim p_t}(\phi(X))]$, and the unwatermarked recovered-token mean $\mu_0$ and covariance $C = \operatorname{Cov}_{H_0}(\phi(Y))$ (centering $h$ by $\mu_0$ removes $(c^\top \mu_0)^2$ null variance without changing signal).

Writing $\beta = \delta / T$ for sampling temperature $T$, first-order expansions express per-frame expected signal, KL write cost, and null variance as the quadratic forms $\beta a^\top A c$, $\frac{1}{2}\beta^2 a^\top B a$, and $c^\top C c$. At a fixed KL budget $\varepsilon$ nats/frame over $n$ frames, the expected detection statistic scales as $\mathbb{E}[Z] \approx \sqrt{2\varepsilon n}\, J(a, c)$, yielding the canonical correlation objective:

$$J(a, c) = \frac{a^\top A c}{\sqrt{a^\top B a}\,\sqrt{c^\top C c}}$$

Its unconstrained maximizers are given by the leading singular vectors of $M = B^{-1/2} A C^{-1/2}$. Moreover, for any fixed embedding vector $a$, the optimal detector $c^\star \propto C^{-1} A^\top a$ acts as a matched filter: $A^\top a$ tracks the embedded signal after retokenization, while $C^{-1}$ suppresses directions that fluctuate heavily on unwatermarked audio.

**3. Pointwise Amplitude Bounds & Alternating SOCP: preventing rare-token spikes from collapsing speech quality**

Directly solving the unconstrained objective $J(a, c)$ fails catastrophically in practice because $B$ and $C$ average over frames, barely penalizing rarely sampled tokens. The unconstrained solution assigns extreme magnitudes to such tokens (up to 217 standard deviations on Moshi stream 2); whenever one enters the top-$k$ candidates, Eq. (1) scales its probability by $e^{\pm \beta g(i)}$ (reaching $e^{\pm 19}$ even at $\delta = 0.07$), forcing or banning it and collapsing speech naturalness (UTMOSv2 drops by 0.48 at $\delta = 0.07$ with only 35% clean TPR). Extreme values of $h$ likewise let a single rare token dominate the detector sum.

Redwing resolves this by fixing the quadratic scales ($a^\top B a \le 1$, $c^\top C c \le 1$, so the typical logit shift is $\delta$ and null variance per frame is 1) and capping every vocabulary entry with a uniform amplitude bound $|g(i)|, |h(i)| \le \kappa$ ($\kappa = 5$):

$$\max_{a, c}\ a^\top A c \quad \text{s.t.} \quad a^\top B a \le 1,\ c^\top C c \le 1,\ |g(i)|, |h(i)| \le \kappa \ \forall i$$

With $c$ fixed, optimizing $a$ (and vice versa) is a convex second-order cone program (SOCP) over the intersection of an ellipsoid and a polytope, solved to $10^{-9}$ tolerance using CVXPY and Clarabel. Starting from the top three singular-vector pairs of $M$ and alternating between $a$ and $c$ yields monotone ascent and convergence, retaining 68%–100% (mean 87%) of the unconstrained optimum $\sigma_1(M)$ on Moshi while spreading the watermark bias smoothly across many tokens.

### Loss & Training
Redwing is completely training-free and leaves all speech model and codec weights untouched. Offline fitting requires only three lightweight steps: counting round-trip substitutions on 20 hours of LibriSpeech to form the $K=16$ spectral basis; estimating $A, B, C, \mu_0$ on a disjoint set of unwatermarked generations (150 WildVoice prompts for Moshi); and running alternating SOCP (up to 150 iterations) per stream. At test time, the detector evaluates the maximum normalized sign correlation over frame offsets $|\tau| \le 2$:

$$Z(\tau) = \frac{\sum_{s \in \mathcal{S}} \sum_t b_{s, t+\tau+d_s}\, h_s(Y_{s,t})}{\sqrt{\sum_{s \in \mathcal{S}} \sum_t h_s(Y_{s,t})^2}}, \qquad Z^\star = \max_{|\tau| \le 2} Z(\tau)$$

where $d_s$ accounts for stream generation delays ($d_1=0, d_{2\dots 8}=1$ for Moshi; $d_s=s-1$ for MOSS-TTS; $d=0$ for single-stream CosyVoice3). Detection thresholds are calibrated once on disjoint unwatermarked clips (1,200 for Moshi, ~1,000 per TTS model) at an empirical $\le 1\%$ FPR and kept fixed across all attacks. Watermark strength $\delta$ is chosen on a validation grid to stay within the per-frame KL divergence budget of KGW at $\delta=2$ ($\delta=0.7$ on Moshi streams 1–4; $\delta=0.9$ on CosyVoice3 and MOSS-TTS streams 1–16).

## Key Experimental Results

### Main Results
Evaluations cover the full-duplex dialogue model Moshi (600 WildVoice test prompts) and two TTS models, CosyVoice3 and MOSS-TTS (~600 test texts each). Table values report TPR (%) $\pm$ 95% Wilson interval half-width at the fixed 1% calibrated FPR threshold after eight consecutive passes through low-bitrate neural codecs. Asterisks (`*`) indicate attacks that also flag more than 5% of unwatermarked test clips (e.g., AudioSeal's FPR rises to 45.9%–75.3% under EnCodec).

| Model / Method | Native (×8) | Mimi (×8) | EnCodec (×8) | SpeechTok. (×8) | SNAC (×8) | DAC16 (×8) |
|---|---|---|---|---|---|---|
| **Moshi — Redwing (Ours)** | **80.7 ± 3.2** | – | **85.0 ± 2.9** | **77.5 ± 3.3** | **93.0 ± 2.1** | 34.2 ± 3.8 |
| Moshi — KGW | 8.3 ± 2.2 | – | 16.5 ± 3.0 | 5.3 ± 1.8 | 63.2 ± 3.8 | 12.5 ± 2.6 |
| Moshi — WMAR FT+Augs | 7.3 ± 2.1 | – | 15.7 ± 2.9 | 2.0 ± 1.2 | 57.2 ± 3.9 | 20.7 ± 3.2 |
| Moshi — AudioSeal | 22.5* ± 3.3 | – | 82.3* ± 3.0 | 1.5 ± 1.0 | 0.0 ± 0.3 | 0.2 ± 0.5 |
| Moshi — CRAW | 0.2 ± 0.5 | – | 38.8 ± 3.9 | 1.2 ± 0.9 | 4.0 ± 1.6 | **47.7 ± 4.0** |
| **CosyVoice3 — Redwing (Ours)** | **84.7 ± 2.9** | **68.8 ± 3.7** | **89.6 ± 2.5** | **61.2 ± 3.9** | **91.9 ± 2.2** | **94.0 ± 1.9** |
| CosyVoice3 — KGW | 9.2 ± 2.3 | 1.2 ± 0.9 | 9.9 ± 2.4 | 2.8 ± 1.4 | 29.3 ± 3.6 | 21.9 ± 3.3 |
| CosyVoice3 — CRAW | 5.7 ± 1.9 | 1.2 ± 0.9 | 61.5 ± 3.9 | 10.7 ± 2.5 | 11.7 ± 2.6 | 69.7 ± 3.7 |
| **MOSS-TTS — Redwing (Ours)** | **99.8 ± 0.5** | **35.9 ± 3.9** | **95.1 ± 1.8** | **65.1 ± 3.8** | **93.1 ± 2.1** | **83.5 ± 3.0** |
| MOSS-TTS — KGW | 6.2 ± 1.9 | 0.3 ± 0.6 | 0.7 ± 0.7 | 0.7 ± 0.7 | 3.8 ± 1.6 | 2.2 ± 1.2 |
| MOSS-TTS — CRAW | 32.4 ± 3.7 | 0.2 ± 0.5 | 23.0 ± 3.4 | 0.7 ± 0.7 | 1.5 ± 1.0 | 33.9 ± 3.8 |

Speech quality (Table 3) stays on par with or slightly better than KGW at equal or lower KL cost. On Moshi non-empty answers, Redwing achieves UTMOSv2 3.05 (vs. 3.15 unwatermarked and 3.06 KGW) while recording the highest DNSMOS Pro (4.47) and NISQAv2 (4.62) among watermarked methods at 1.52 KL/frame (vs. 1.73 for KGW). On CosyVoice3, every quality metric shifts by at most 0.01 (UTMOSv2 2.91 vs. 2.91 unwatermarked); on MOSS-TTS, UTMOSv2 drops by 0.12 (vs. 0.09 for KGW). By contrast, CRAW—the only post-hoc baseline surviving any neural codec—reduces UTMOSv2 by more than 0.20 across all three models.

### Ablation Study
Ablations on Moshi (Table 18) remove one design component at a time, selecting each variant's budget-matched $\delta$ under the same validation KL rule:

| Config | $\delta$ | KL/frame | UTMOSv2 | Clean TPR | Mimi (×8) | EnCodec (×8) | SpeechTok. (×8) | DAC16 (×8) | Note |
|---|---|---|---|---|---|---|---|---|---|
| **Redwing (full model)** | 0.70 | 1.52 | 3.05 ± 0.03 | **94.8 ± 1.8** | **80.7 ± 3.2** | **85.0 ± 2.9** | **77.5 ± 3.3** | 34.2 ± 3.8 | full spectral basis + decoupled SOCP + bounds |
| Random basis | 0.70 | 1.60 | 3.12 ± 0.03 | 92.0 ± 2.2 | 52.3 ± 4.0 | 36.0 ± 3.8 | 24.5 ± 3.4 | 45.5 ± 4.0 | 16 random orthonormal directions (-28.4% Mimi) |
| Transition basis ($P$) | 0.65 | 1.55 | 2.99 ± 0.03 | 92.7 ± 2.1 | 68.5 ± 3.7 | 73.8 ± 3.5 | 68.5 ± 3.7 | **56.5 ± 4.0** | leading singular vectors of $P$ (-12.2% Mimi) |
| Random function ($h=g$) | 1.00 | 1.64 | 3.10 ± 0.03 | 79.7 ± 3.2 | 16.8 ± 3.0 | 19.5 ± 3.2 | 6.8 ± 2.0 | 14.8 ± 2.8 | fixed random function, no solve (-63.9% Mimi) |
| Detection with $h:=g$ | 0.70 | 1.52 | 3.05 ± 0.03 | 93.3 ± 2.0 | 76.5 ± 3.4 | 80.0 ± 3.2 | 75.8 ± 3.4 | 54.2 ± 4.0 | reusing $g$ as detector (-4.2% Mimi) |
| No bounds ($\kappa=\infty$) | 0.07 | 0.91 | 2.71 ± 0.05 | 36.3 ± 3.8 | 18.7 ± 3.1 | 25.2 ± 3.5 | 12.0 ± 2.6 | 15.2 ± 2.9 | unbounded spikes force tiny $\delta$ and hurt quality |
| KGW (baseline) | 2.00 | 1.73 | 3.06 ± 0.04 | 78.5 ± 3.3 | 8.3 ± 2.2 | 16.5 ± 3.0 | 5.3 ± 1.8 | 12.5 ± 2.6 | green-list baseline collapses after 8 passes |

### Key Findings
- **All three design pillars contribute materially**: removing amplitude bounds ($\kappa=\infty$) forces $\delta$ down to 0.07 to stay within budget, tanking UTMOSv2 to 2.71 and 8-pass Mimi TPR to 18.7%; replacing the solved functions with a random function drops Mimi TPR to 16.8%; swapping the self-loop-free Laplacian basis for a random orthonormal basis or the singular vectors of $P$ reduces Mimi TPR by 28.4 and 12.2 points, respectively.
- **Strong cross-codec transfer and pitch-shift resilience**: even though Redwing is fitted solely to each model's native codec, it retains above 50% TPR after eight foreign-codec passes in 12 of 14 model-codec pairs. Under pitch shifts ($\pm 1, \pm 2$ semitones), every post-hoc baseline collapses to 0–2% TPR, whereas Redwing preserves 67%–100% TPR across all three models.
- **Tight false-positive control and clip-length dependence**: on 1,000 real human recordings (WildVoice), Redwing's FPR stays at or below 0.8% across all ten codecs (compared with 42.2% under Mimi and 79.1% under EnCodec for AudioSeal). Because $Z$ scales with $\sqrt{n}$, 72 of Redwing's 116 misses after eight Mimi passes on Moshi occur in short answers of at most 4 s (38–50 frames), whereas answers longer than 8 s reach 96.5%–100% TPR.
- **Clear complementarity with post-hoc waveform watermarks**: Redwing still achieves 90.7%–100% TPR under high-fidelity codecs (MP3, AAC, Opus, DAC44) except DAC24 on Moshi (64.0%), while post-hoc methods like CRAW and AudioSeal reach ~100% and resist time shifts and cropping. Conversely, Redwing dominates under repeated low-bitrate neural resynthesis and pitch shifts.

## Highlights & Insights
- **Turning channel noise into a spectral prior**: rather than suffering retokenization errors passively (KGW) or fine-tuning the codec to fight them (WMAR), Redwing models the empirical substitution graph and aligns the watermark with its low-frequency Laplacian eigenmodes. This yields a training-free drop-in watermark that adapts to any released speech model and codec.
- **High-leverage mathematical and engineering insights**: the paper pairs a clean CCA/matched-filter formulation with two crucial empirical diagnostics—self-loop removal prevents high-survival tokens from localizing the basis, and pointwise $\ell_\infty$ bounds solved via alternating SOCP prevent rare-token spikes from destroying audio naturalness. Both techniques transfer naturally to any discrete-token generative watermark (such as VQ-based autoregressive image or video models).
- **Rigorous, fair evaluation protocol**: matching methods at equal KL divergence per frame and auditing post-attack FPR on both unwatermarked generations and human recordings exposes failure modes like AudioSeal's upward score drift under EnCodec/Mimi, setting a stronger standard for audio watermarking benchmarks.

## Limitations & Future Work
- **Vulnerability to temporal desynchronization**: like all token-level watermarks, the $|\tau| \le 2$ offset search recovers whole-frame shifts only. Sub-frame shifts (20/40 ms on 80 ms frames), speed changes ($\ge 2\%$), and 50% cropping misalign the frame grid and drop TPR to 2%–10%; multi-offset sub-frame re-encoding could help fractional shifts at higher compute and threshold cost.
- **Weak evidence on very short utterances**: because detection power grows with $\sqrt{n}$, 3–4 s Moshi replies drop to 39.5% TPR after eight Mimi passes, limiting reliability on brief voice commands.
- **Single-codec fitting gaps**: fitting only to the native codec leaves a few weak foreign-codec pairs (e.g., Moshi under DAC16 at 34.2% and MOSS-TTS under Mimi at 35.9%). Building a joint substitution graph across multiple codecs—or combining Redwing with a post-hoc waveform watermark—is a natural next step.
- **Pending code release and automated quality metrics**: full source code awaits corporate legal review, and speech quality is evaluated strictly with automated predictors (UTMOSv2, DNSMOS Pro, NISQA) without human MOS listening tests.

## Related Work & Insights
- **vs KGW (Kirchenbauer et al., 2023)**: KGW uses one random binary green list for both biasing and detection, losing signal whenever retokenization changes token identity; Redwing replaces it with a smooth real-valued spectral basis and separately optimized $(g, h)$, jumping from 8.3% to 80.7% TPR after eight Mimi passes at matched KL cost.
- **vs WMAR (Jovanović et al., 2025)**: WMAR fine-tunes the neural codec to boost token survival under KGW, altering unwatermarked audio quality yet still falling to $\le 7.3\%$ TPR after eight Mimi passes; Redwing keeps the codec untouched and adapts the watermark to the channel, achieving an order-of-magnitude gain.
- **vs HiPT (Milis et al., 2026)**: HiPT also exploits retokenization confusions, but applies KGW to hard token clusters with a shared random green list; Redwing uses continuous Laplacian smoothness and jointly optimized decoupled functions while avoiding HiPT's severe false-positive rate on unwatermarked Moshi speech.
- **vs Post-hoc audio watermarks (AudioSeal / WavMark / Timbre / CRAW)**: Post-hoc models are generator-agnostic and robust to waveform-preserving codecs, cropping, and time shifts, but fail under repeated low-bitrate neural resynthesis and pitch shifts (and CRAW degrades UTMOSv2 by $>0.2$); Redwing exhibits the complementary robustness profile.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reframes codec retokenization as a self-loop-free substitution graph Laplacian basis and pairs CCA/matched-filter theory with amplitude-bounded alternating SOCP for decoupled embedding and detection.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates three speech models (dialogue + two TTS), ten codecs, and broad signal-processing attacks under KL-matched budgets with thorough post-attack FPR audits and ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crystal-clear problem framing, tight interplay between proofs and practical failure-mode diagnostics, and candid reporting of limitations and baseline anomalies.
- Value: ⭐⭐⭐⭐☆ Immediately deployable without retraining existing speech language models and delivers huge gains against neural codec resynthesis; solving sub-frame/crop synchronization would unlock full production readiness.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] On the Salience of Low-Probability Tokens for AI-Generated Text Detection: A Multiscale Uncertainty Perspective](../../ICML2026/aigc_detection/on_the_salience_of_low-probability_tokens_for_ai-generated_text_detection_a_mult.md)
- [\[ICLR 2026\] Spherical Watermark: Encryption-Free, Lossless Watermarking for Diffusion Models](../../ICLR2026/aigc_detection/spherical_watermark_encryption-free_lossless_watermarking_for_diffusion_models.md)
- [\[ICLR 2026\] Attack-Resistant Watermarking for AIGC Image Forensics via Diffusion-based Semantic Deflection](../../ICLR2026/aigc_detection/attack-resistant_watermarking_for_aigc_image_forensics_via_diffusion-based_seman.md)
- [\[ICLR 2027\] Verus-Insight: Towards Explainable Artifact Detection in AI-Generated Videos](verus-insight_towards_explainable_artifact_detection_in_ai-generated_videos.md)
- [\[ICLR 2027\] IVT-Guard: All-in-One Reasoning Model for AI-Generated Content Detection](ivt-guard_all-in-one_reasoning_model_for_ai-generated_content_detection.md)

</div>

<!-- RELATED:END -->

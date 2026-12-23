---
title: >-
  [Paper Note] Deferred Audio Pruning with Local Audio-Visual Dynamics for Omni-Modal Token Compression
description: >-
  [AAAI2027][VLM Efficiency][Token Pruning] A-PACK preserves audio until multimodal fusion and reduces 7B prefill FLOPs by about 78% while retaining 97.0% mean relative accuracy on four benchmarks.
tags:
  - AAAI2027
  - VLM Efficiency
  - Token Pruning
  - Audio–Visual Alignment
  - KV Cache
content_hash: 3162b27542dbf5a1
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/vlm_efficiency/deferred_audio_pruning_with_local_audio-visual_dynamics_for_omni-modal_token_com/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/vlm_efficiency/deferred_audio_pruning_with_local_audio-visual_dynamics_for_omni-modal_token_com/) for clean math rendering, diagrams, and cross-venue search.

# Deferred Audio Pruning with Local Audio-Visual Dynamics for Omni-Modal Token Compression

**Conference**: AAAI2027 (acceptance reported by the authors)  
**arXiv**: [2608.08794](https://arxiv.org/abs/2608.08794)  
**Area**: Multimodal Efficiency  
**Keywords**: omni-modal large language models, token pruning, local audio–visual dynamics, centered kernel alignment, KV cache  
**Web**: [https://en.papernotes.org/AAAI2027/vlm_efficiency/deferred_audio_pruning_with_local_audio-visual_dynamics_for_omni-modal_token_com/](https://en.papernotes.org/AAAI2027/vlm_efficiency/deferred_audio_pruning_with_local_audio-visual_dynamics_for_omni-modal_token_com/)  

## TL;DR

A-PACK preserves audio while local audio–visual dynamics guide visual compression, then prunes both modalities layer by layer according to query relevance; at the aggressive Qwen2.5-Omni-7B setting, it cuts prefill FLOPs by about 78% and retains 97.0% of full-token accuracy on average across four primary benchmarks.

## Background & Motivation

Omni-modal large language models (LLMs) can use what they see and hear to answer a question, but they must first process a potentially long audio–visual sequence and then consult the corresponding key–value (KV) cache during decoding. Methods such as OmniZip and OmniSelect decide what to keep from both modalities before the LLM, potentially saving computation in every decoder layer. Coarse text-based scoring is possible there, but the evidence has not yet interacted inside the decoder. A brief spoken cue may become important only when interpreted in light of the question; once deleted, it cannot be recovered by later layers.

Audio and video do not offer the same savings per token removed. On AVUT and WorldSense, the authors replaced equal-duration audio and video blocks with their mean embeddings, reran the decoder at fixed sequence length and positions, and measured the KL divergence from the original answer distribution per token in each block, averaged across blocks. The paper reports 9.8× higher per-token sensitivity and 1.7× higher effective rank for audio, where effective rank is the exponential of the Shannon entropy of the normalized singular-value spectrum. These are occlusion and representation statistics for the two benchmarks, not evidence that every audio token is more valuable. Moreover, even intact audio may guide visual selection poorly if global pointwise matching links a sound to a recurring scene far away in time.

**Core Idea**: Use intact audio to guide local visual-budget allocation, then decide which audio–visual tokens and cache entries to discard after the model has seen their joint context.

## Method

### Overall Architecture

A-PACK takes audio tokens, visual tokens, and a text query. Before the LLM, **Local Alignment and Budget Allocation** preserves all audio, and **Segment Anchor Deduplication** compresses the visual sequence; once early decoder layers have built joint context, **Progressive Query Pruning** starts removing audio and visual tokens together with their KV-cache entries. The compressor produces a shorter token sequence and corresponding cache, while the original backbone generates the answer without additional training supervision.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Audio, video, query"] --> B["Local Alignment and<br/>Budget Allocation"]
    B -->|Visual tokens and frame budgets| C["Segment Anchor<br/>Deduplication"]
    A -->|Intact audio and query| D["Early decoder layers<br/>Build joint context"]
    C -->|Retained visual tokens| D
    D --> E["Progressive Query<br/>Pruning"]
    E --> F["Shorter KV cache<br/>Backbone generates answer"]
```

### Key Designs

**1. Local Alignment and Budget Allocation: use co-variation to find when to preserve visual evidence**

Before the LLM, A-PACK reserves room for every audio token and assigns the rest of the joint budget to video. It mean-pools the visual tokens in each frame and resamples the audio representations onto the video frame axis. Resampling serves the scorer; it does not replace the audio tokens sent to the model. In each sliding window of length $w=3$, it stacks and centers the frame-level representations $A_f$ and $V_f$ separately, then scores the center frame with linear centered kernel alignment (CKA). This compares how the representations vary within the window rather than looking for the most similar token pair. Repeated images or sounds cannot earn a high score merely by resembling a counterpart far away in time.

$$
c_f = \frac{\lVert V_f^\top A_f\rVert_F^2}{\lVert A_f^\top A_f\rVert_F\,\lVert V_f^\top V_f\rVert_F}.
$$

Visual allocation also needs to account for what the question asks. A-PACK segments the video using smoothed cosine similarity between consecutive frames, then estimates frame relevance from the smoothed cosine similarity between frame and query embeddings. Each segment receives a weighted combination of its maximum and mean frame relevance, multiplied by the square root of its frame count. The maximum protects brief evidence, the mean rewards sustained evidence, and the square root prevents the allocation from growing linearly with duration. The normalized segment score is broadcast to its frames and blended with normalized CKA to produce the base score used when alignment is strong.

If narration precedes the visible action, a short synchronized window can miss a meaningful correspondence. The paper gates the scoring rule on clip-mean window CKA: above $\tau=0.78$, it uses the base score (segment importance weight $\gamma=0.9$); otherwise, it replaces the base score with a blend of min–max-normalized local CKA and direct similarity ($1$ minus the normalized audio–visual token distance, with direct-term weight $\beta=0.90$). The gated score determines each frame's share of the global visual budget. Audio therefore guides where to allocate visual capacity, rather than directly selecting an image token.

**2. Segment Anchor Deduplication: preserve coverage in the first frame and changes in later frames**

The first frame of a segment serves as its anchor. Density-aware farthest-point sampling (DA-FPS) starts with the densest token and then favors tokens that remain dissimilar even to their closest representative in the selected set, while still lying in a dense neighborhood. Local density uses neighboring cosine similarities and token coverage. Density alone can concentrate selections in a few repetitive regions, whereas distance alone can favor outliers; combining them aims to cover representative content within the budget.

In each subsequent frame, the method compares tokens with anchor representations at the same spatial positions and prioritizes the least similar ones within the frame's budget. Unchanged regions generally do not justify repeated attention cost, whereas newly visible objects or actions are more likely to survive. This relies on meaningful continuity segments: when rapid motion changes what appears at a given location, same-position similarity is a deduplication cue rather than an exact motion correspondence.

**3. Progressive Query Pruning: make audio eligible for removal only after fusion**

Early decoder layers still process intact audio, compressed video, and the original question. From the middle layer onward, each pruning step takes the query vector of the last question token, computes scaled dot products with the surviving audio and visual keys, applies a softmax over the current multimodal candidates, and averages scores across attention heads. Audio and video share a ranking rather than having separate pruning quotas; the query text is not part of this candidate set. Scoring reuses the query and keys, with no extra decoder pass or full attention matrix materialization.

Each pruning layer keeps the highest-ranked $\lceil(1-P)|S|\rceil$ tokens, where $S$ is the candidate set before pruning at that layer and $P$ is the per-layer drop ratio. Discarded tokens do not enter later layers, and their corresponding KV-cache entries are removed. Applying the ratio to the survivors rather than the original sequence progressively shortens the upper-layer sequence and the cache accessed during generation. The method spends early-layer computation to let the evidence interact, then saves computation in later layers instead of making every decision before fusion.

### A Worked Example

Figure S9 asks for the interval containing a sharp clapping sound. A-PACK sends the intact clapping audio into the LLM, while local alignment gives co-occurring frames a chance to receive visual budget and the anchor step filters repeated content. Inside the LLM, attention from the question, now contextualized with both modalities, determines which evidence survives. A-PACK answers 0:03–0:05 correctly; OmniZip selects 0:07–0:09. The figure illustrates evidence retention and the final answer, not the scores at each pruning layer.

### Loss & Training

The method adds no loss function and does not fine-tune the backbone. The 35% / 25% target tiers use joint pre-LLM token retention of 50% / 35% and per-layer pruning of 10% / 15%, respectively. Progressive pruning starts at layer 14 for 7B and layer 18 for 3B. The target FLOPs ratio, pre-LLM retention, and retention at the end of prefill are three different quantities.

## Key Experimental Results

### Main Results

These representative comparisons from Table 1 use the same Qwen2.5-Omni backbones without fine-tuning. Mean relative accuracy averages the accuracy ratios to Full Tokens separately for each of the four primary benchmarks; the AVUT and DailyOmni columns give absolute accuracies. The four benchmarks are AVUT, WorldSense, Video-MME without subtitles, and DailyOmni; AVHBench is a separate diagnostic and does not enter the mean. Some baselines run out of memory on Video-MME; their three-benchmark means are not directly comparable with the four-benchmark means below.

| Backbone | Target FLOPs tier | Method | Prefill FLOPs estimated from recorded lengths (T) | Final retention (%) | AVUT (%) | DailyOmni (%) | Mean relative accuracy (%) |
|---|---:|---|---:|---:|---:|---:|---:|
| 7B | 100% | Full Tokens | 67.9 | 100.0 | 64.5 | 63.0 | 100.0 |
| 7B | 35% | OmniZip | 22.9 | 40.2 | 62.4 | 58.9 | 97.0 |
| 7B | 35% | A-PACK | 22.9 | 16.8 | 64.0 | 60.8 | 98.8 |
| 7B | 25% | OmniZip | 16.7 | 31.0 | 59.3 | 55.9 | 92.8 |
| 7B | 25% | A-PACK | 15.0 | 5.6 | 62.2 | 59.5 | 97.0 |
| 3B | 100% | Full Tokens | 34.9 | 100.0 | 62.5 | 61.6 | 100.0 |
| 3B | 35% | OmniZip | 10.8 | 40.2 | 60.1 | 57.2 | 96.7 |
| 3B | 35% | A-PACK | 10.5 | 16.8 | 60.7 | 57.8 | 97.2 |
| 3B | 25% | OmniZip | 7.7 | 31.0 | 57.0 | 54.2 | 92.3 |
| 3B | 25% | A-PACK | 6.7 | 5.6 | 59.3 | 57.3 | 95.5 |

At the 25% tier for 3B, §4.2 reports a 1.6-point lead over the runner-up. In Table 1, the highest baseline with results on all four benchmarks is OmniZip (92.3%), which trails A-PACK (95.5%) by 3.2 points; FlashVID's 93.9% covers only three benchmarks. The table values are retained here without treating the two averages as comparable.

At the 25% target tier for 7B, A-PACK reduces prefill FLOPs from 67.9 T to 15.0 T while retaining 97.0% mean relative accuracy across four benchmarks. The FLOPs estimate uses recorded per-layer sequence lengths; it is not an end-to-end speedup. On AVUT, Table 2 reports GPU memory falling from 24.0 GB to 21.7 GB, with a 1.99× prefill speedup and a 2.10× end-to-end speedup. Figure 4 separately reports decoding throughput rising from 17.3 to 36.3 tokens/s, also about 2.10×, but this measures a different quantity.

### Ablation Study

The stage-combination ablation in Table 3 uses Qwen2.5-Omni-7B and 50% joint retention before the LLM, except for the uncompressed reference. The FLOPs column is relative to Full Tokens. Realized costs differ across configurations, so not every accuracy gap can be attributed solely to the scorer.

| Pre-LLM | Inner-LLM | AVUT (%) | DailyOmni (%) | Prefill FLOPs (relative) |
|---|---|---:|---:|---:|
| Full | Full | 64.5 | 63.0 | 100% |
| Random | Random | 61.5 | 56.6 | 38.3% |
| Random | A-PACK | 61.6 | 56.4 | 32.4% |
| A-PACK | Random | 63.3 | 58.4 | 38.2% |
| A-PACK | FastV | 62.6 | 57.9 | 32.7% |
| A-PACK | DyCoke | 63.0 | 57.8 | 39.8% |
| A-PACK | A-PACK | 64.2 | 58.5 | 32.4% |

### Key Findings

- At the same 32.4% FLOPs and with identical inner-LLM pruning, replacing random pre-LLM selection with A-PACK raises AVUT and DailyOmni accuracy by 2.6 and 2.1 percentage points. Keeping the A-PACK front end and replacing random inner pruning reduces compute while adding 0.9 and 0.1 percentage points, respectively.
- In the WorldSense window sweep, $w=3$ outperforms wider temporal windows and the within-frame spatial CKA control at $w=1$. Holding the rest of the compressor fixed, gated CKA improves over static cosine in all eight WorldSense domains (Figure 7, paired exact McNemar test, $p=0.0117$); that does not imply that increasing the CKA weight alone helps.
- Relative to static audio–visual cosine on AVHBench, gated CKA raises pooled recall from 74.5% to 77.0% and F1 from 73.9% to 74.8% (Table 4). But V→A accuracy falls from 76.3% to 75.0% (Table S6), so the gains are not uniform.

## Highlights & Insights

- The key choice is when audio becomes eligible for pruning, not how much audio is removed in total. Separating coarse frame allocation from query attention inside the decoder means the front-end scorer need not decide on its own whether a fleeting sound is important.
- Cross-modal alignment and within-modality deduplication solve different problems. The first determines where to spend the budget in time; the second determines which visual content need not be paid for again within a segment.
- Compare multi-stage compressors using per-layer FLOPs, final retention, and measured latency together. A short sequence in the last layer does not imply short sequences in early layers, and the encoder and selection logic still take wall-clock time.

## Limitations & Future Work

- Precise temporal localization can still fail: in Figure S10, relevant audio and video survive, but the model predicts laughter at 0:09–0:11 rather than the reference 0:05–0:07. A short window preserves the neighborhood of an event without explicitly protecting an acoustic transition, and inner pruning can still remove details.
- Results come from the 7B/3B checkpoints of one model family. The efficiency protocol uses a single A6000, batch size 1, and a 128-frame cap. Denser audio tokenization, larger audio–video offsets, or different deployment conditions could change the trade-off of keeping all audio.
- A testable extension is to adapt temporal granularity to the query: reserve capacity for brief acoustic transitions when the question asks for second-level timing, and compare localization error, not just aggregate accuracy, at the same measured cost.

## Related Work & Insights

- **vs OmniZip**: OmniZip compresses both streams before the LLM using audio saliency and pointwise cross-modal cues. A-PACK keeps audio until after fusion and allocates early visual capacity using local structure. In the paper's fixed-budget control, disabling OmniZip's audio pruning and adjusting the visual budget alone also improves AVUT and WorldSense (Appendix D.2).
- **vs FastV**: In this comparison, FastV prunes visual tokens using layer-3 attention. A-PACK shortens the visual input first, then waits until the middle of the decoder to prune both streams. This changes both the sequence lengths across layers and the evidence available for pruning.

## Rating

- Novelty: 4/5. It combines modality-specific pruning timing with local structural alignment; the individual pruning mechanisms are not new.
- Experimental Thoroughness: 4/5. Stage ablations, alignment controls, and runtime measurements are included, but only one backbone family is tested.
- Writing Quality: 4/5. The mechanism and main comparison are clear, though target tiers, realized FLOPs, and final retention must be read separately.
- Value: 4/5. The method is directly relevant to long audio–visual inference, but precise temporal localization still warrants separate testing.

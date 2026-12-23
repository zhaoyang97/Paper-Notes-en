---
title: >-
  [Paper Note] MemLife: Curating and Reasoning over Long-Term Egocentric Video Memories
description: >-
  [ICLR 2027][Video Understanding][Egocentric Video Memory] MemLife compacts long-term egocentric videos into entity-grounded, first-person text episodes with a time-indexed agentic reader, and MemOpt optimizes the writer alone via multi-granular FIRM RL to outperform prior baselines by 8.4–17.0% at 0.67–0.68 MB/h storage.
tags:
  - ICLR 2027
  - Video Understanding
  - Egocentric Video Memory
  - Multimodal Agent
  - Reinforcement Learning
date: 2026-12-19
content_hash: abf71de920ee01e4
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_understanding/memlife_curating_and_reasoning_over_long-term_egocentric_video_memories/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_understanding/memlife_curating_and_reasoning_over_long-term_egocentric_video_memories/) for clean math rendering, diagrams, and cross-venue search.

# MemLife: Curating and Reasoning over Long-Term Egocentric Video Memories

**Conference**: ICLR 2027  
**arXiv**: [2609.40195](https://arxiv.org/abs/2609.40195)  
**OpenReview**: [https://openreview.net/forum?id=gxtzawi49a](https://openreview.net/forum?id=gxtzawi49a)  
**Code**: [https://github.com/facebookresearch/MemLife](https://github.com/facebookresearch/MemLife)  
**Area**: Video Understanding  
**Keywords**: Long-Term Egocentric Video, Memory Systems, Multimodal Agents, Reinforcement Learning, Video QA  
**Web**: [https://en.papernotes.org/ICLR2027/video_understanding/memlife_curating_and_reasoning_over_long-term_egocentric_video_memories/](https://en.papernotes.org/ICLR2027/video_understanding/memlife_curating_and_reasoning_over_long-term_egocentric_video_memories/)  

## TL;DR
This paper introduces MemLife, a multimodal memory system that compacts long-term egocentric video into time- and entity-grounded first-person text episodes read by a time-indexed agentic reader, together with MemOpt, a reinforcement learning framework that optimizes only the memory writer via multi-granular FIRM rewards—outperforming the strongest prior baselines by 8.4–17.0% across four long-horizon benchmarks without query-time video access while keeping storage at 0.67–0.68 MB/h.

## Background & Motivation
Wearable devices such as smart glasses continuously capture egocentric video of daily life. Once personal histories accumulate to tens or hundreds of hours across weeks and months, reprocessing raw video frames for every user question becomes computationally prohibitive. Existing systems address this by compacting video streams into persistent natural-language text memories (e.g., Video ReCap, EgoRAG, Video-RAG) or layering hierarchical summaries and entity scene graphs on top (e.g., EGAgent, WorldMM, VideoARM), then retrieving evidence at query time. Yet in realistic long-horizon QA, these pipelines fail in two recurring ways: aggressive write-time compression drops subtle details that future questions depend on, while loose compression bloats retrieval with trivial details or plants hallucinated claims unsupported by the video; at read time, repeating daily routines expand retrieval competition so single-shot search easily misses or conflates events from different days.

A deeper bottleneck is that most video memory writers rely purely on heuristic prompt engineering. The few learned approaches (such as EgoButler, M3-Agent, VST, and TaskMem) either distill static demonstrations from stronger models—limiting adaptability—or optimize end-to-end against final multi-turn QA accuracy. Because final-answer correctness conflates memory quality with stochastic tool-calling noise from the reader, end-to-end task rewards provide a noisy and expensive supervision signal for writer optimization.

This paper isolates *what to write into memory* as a standalone lever and tackles it in two stages: first designing a clean, low-footprint episodic memory system (MemLife), then training the writer alone with decoupled, information-theoretically grounded RL (MemOpt). **Core idea: compact egocentric video clips independently into time-anchored, cross-modally entity-grounded first-person text episodes accessed by a time-indexed agentic reader in chronological order, and optimize only the writer with multiplicative multi-granular FIRM rewards (faithfulness, informativeness, and retrievability) without stronger teacher models or online reader rollouts.**

## Method

### Overall Architecture
Given a video stream divided into $T$ 30-second segments—each consisting of sampled visual frames, aligned speech transcripts, and start/end timestamps—MemLife cleanly decouples question-independent memory writing from question-dependent reading. The writer converts each segment independently into a timestamped text episode indexed with dense embeddings, while the agentic reader executes multi-round tool calls under causal timestamp constraints and orders retrieved episodes chronologically before answering. On top of MemLife, MemOpt freezes the reader and updates only the writer parameters $\theta$ via token-level group-relative policy optimization (GRPO), using training question–evidence annotations and frozen evaluators cloned from the initial writer backbone.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Egocentric Video Stream<br/>30s clips (8 frames + ASR transcript)"] --> B["Independent Multimodal Memory Writer<br/>AV fusion + entity grounding + first-person narration"]
    B --> C["Persistent Episodic Text Memory<br/>Timestamps + BGE vector index"]
    C --> D["Time-Indexed Agentic Reader<br/>Rewrite / SearchMemory / FetchMemory<br/>chronological ordering (optional FetchVideo)"]
    D --> E["Final Answer"]
    B -.->|Sample G candidate memories| F["Information-Decomposed FIRM Rewards<br/>Token faithfulness × fact entailment × trace replay"]
    D -.->|Cache fixed retrieval traces per epoch| F
    F --> G["Multi-Granular Group-Relative Optimization<br/>Multiplicative fusion + token-level GRPO"]
    G -->|Update writer parameters θ| B
```

### Key Designs

**1. Independent Multimodal Memory Writer: preserving audiovisual evidence and query alignment without sequential error propagation**

Because future questions are unknown at write time, each memory entry must capture cues from both vision and speech while staying easy to match against personal queries. MemLife segments videos into 30-second clips, feeds 8 frames (704-pixel resolution) alongside the aligned transcript to the writer, generates a greedy description capped at 512 tokens, and indexes it with `BAAI/bge-large-en-v1.5`. Writing follows three principles: multimodal fusion combines visual actions and spoken dialogue in one episode; entity grounding links named people and objects from speech directly to their visual referents rather than vague pronouns; and first-person narration writes from the wearer's "I" perspective, matching how users ask about their own past and narrowing the query–memory gap.

Crucially, each segment is written independently. The authors explicitly tested conditioning the writer on the preceding segment's text or multimodal context and found that both variants hurt overall SuperMemory-VQA accuracy (dropping from 56.50% to 54.25%–54.90%), particularly on in-context retrieval, timeline reconstruction, and object-location memory. Independent writing therefore eliminates error propagation while keeping compute and storage strictly linear in recording duration.

**2. Time-Indexed Agentic Reader: unifying semantic search, temporal interval fetching, and chronological ordering**

Across multi-day histories filled with recurring routines, single-pass semantic retrieval often retrieves fragments out of order or misses surrounding context. MemLife's reader operates as a multi-round agent (up to 10 rounds, averaging ~3 rounds in practice) over five actions clipped to the question timestamp $\tau_q$: `Rewrite` refines the question into targeted search queries and/or time intervals; `SearchMemory` performs dense similarity search within an optional time window (up to 32 entries); `FetchMemory` pulls all consecutive text episodes inside a chosen interval (up to 64 entries) to inspect full local context; `FetchVideo` is enabled only in the video-accessible variant MemLife-V to sample up to 50 raw frames when fine visual inspection is needed; and `Answer` synthesizes the final response.

Regardless of which search round surfaced each episode, the reader sorts all retrieved entries chronologically before reasoning. Ablations confirm complementary roles: time anchoring mainly boosts retrieval recall on long histories, whereas chronological ordering consistently raises answer accuracy even when recall barely changes, because presenting events in temporal sequence eases multi-day causal reasoning.

**3. Information-Decomposed FIRM Rewards: three decoupled, reader-noise-free signals for writer quality**

To explain why end-to-end QA accuracy is a poor writer reward, the authors derive an exact information-theoretic decomposition for a memory-only reader. The extra uncertainty about answer $A$ when relying on retrieved context $C_Q$ instead of the full video history $\mathcal{V}$ splits into two conditional mutual information terms:

$$H(A\mid Q,C_Q)-H(A\mid Q,\mathcal{V})=\underbrace{I(A;\mathcal{V}\mid Q,\mathcal{M})}_{\Delta_{\mathrm{inf}}\text{: memory writing loss}}+\underbrace{I(A;\mathcal{M}\mid Q,C_Q)}_{\Delta_{\mathrm{ret}}\text{: memory recall loss}}$$

Expanding the answerer's negative log-likelihood further shows that hallucinated memory content mixes with answerer reasoning errors inside the same KL mismatch term. MemOpt therefore decomposes writer supervision into three FIRM signals, reusing a frozen copy of the initial writer backbone for all evaluators so no stronger teacher model is required:

- **Faithfulness**: Since hallucinations often span only a few tokens, the frozen evaluator inspects the source clip's 8 frames and transcript and is prompted to copy supported text verbatim while minimally correcting unsupported spans. Under the candidate's original prefix, each token is scored by the probability gap between the evaluator's top continuation and the candidate token:

$$R_{\mathrm{faith},i,t}=1-\left[\max_{w}p_{\mathrm{faith}}(w\mid c,y_i,y_{i,<t})-p_{\mathrm{faith}}(y_{i,t}\mid c,y_i,y_{i,<t})\right]$$

This concentrates the penalty on the first token of an unsupported span; human inspection of 50 flagged spans confirmed that 39 (78%) were genuinely unsupported by the source clip.

- **Informativeness**: During training only (the writer never sees questions at train or test time), the frozen extractor identifies a source-grounded key fact $k_{c,q}$ supporting each question–answer pair $(q,a_q)$ linked to segment $c$. A frozen entailment judge then estimates $P_{\mathrm{ent}}(y\Rightarrow k_{c,q})$, averaged over all training questions supported by $c$ to yield $R_{\mathrm{inf}}(c,y)$. Unsupported details are handled by faithfulness rather than penalizing valid details unrelated to training questions.

- **Retrievability**: To avoid running slow, noisy multi-turn reader rollouts for every sampled candidate, MemOpt rebuilds the memory bank at the start of each epoch, runs the frozen MemLife reader once on every training question, and caches its search queries, time windows, retrieval budgets, and fetched intervals. During each training step, candidate $y$ simply replaces segment $c$'s entry in the bank and replays the cached actions to check whether $y\in\mathcal{C}_q$, yielding $R_{\mathrm{ret}}(c,y)$ with zero reader execution variance.

**4. Multi-Granular Group-Relative Optimization: multiplicative aggregation and length-balanced token-level GRPO**

Additive reward combinations allow a writer to game informativeness or recall by generating verbose, partially hallucinated descriptions. MemOpt multiplies the three signals at every token $t$ of candidate $y_i$: $x_{i,t}=R_{\mathrm{faith},i,t}\,R_{\mathrm{inf}}(c,y_i)\,R_{\mathrm{ret}}(c,y_i)$, so a token receives high credit only when it is faithful and its episode is both informative and retrievable.

Standard GRPO broadcasts one scalar advantage per sequence, which would wash out token-level faithfulness. To preserve token variation without letting longer candidates dominate group statistics, MemOpt averages within each candidate first and then computes group mean $\mu_g$ and variance $\sigma_g^2$ across the $G$ sampled rollouts:

$$\bar{x}_i=\frac{1}{L_i}\sum_{t=1}^{L_i}x_{i,t},\qquad\mu_g=\frac{1}{G}\sum_{i=1}^{G}\bar{x}_i,\qquad\sigma_g^2=\frac{1}{G}\sum_{i=1}^{G}\frac{1}{L_i}\sum_{t=1}^{L_i}(x_{i,t}-\mu_g)^2$$

Token advantages $\widetilde{A}_{i,t}=(x_{i,t}-\mu_g)/(\sigma_g+\epsilon_{\mathrm{n}})$ are clipped, whitened over response tokens, and optimized with the clipped GRPO objective plus a KL penalty against the frozen initial writer.

### A Worked Example
Consider a SuperMemory-VQA conversational memory question: *"What did C say earlier about exactly what sensors the AI glasses use?"* In the 30-second card-game clip, `[A]` asks whether audio and video are recorded and `[C]` replies *"Audio, video, your eye gaze, and also your head orientation."* The zero-shot MemLife writer captures the sensor list but misattributes `[C]`'s line to the wearer ("I respond..."), so after a single `SearchMemory` call finds the clip, the reader sees no record of `C` and declares the question unanswerable. After MemOpt, the writer preserves exact `[A]`/`[C]` speaker labels and content, letting the reader answer correctly in 2 rounds (1 search + answer). On a negation question from EgoLifeQA (*"What does Alice not eat?"*), an initial search over the answer options fails; the reader invokes `Rewrite` in round 2 to query around negation, retrieves Alice saying *"I don't eat cream,"* and answers accurately in round 3.

### Loss & Training
- **Data split**: MemOpt trains solely on SuperMemory-VQA subjects S1–S6 (1,451 of 4,445 segments carry verified evidence, covering 1,653 questions and 3,055 question–segment pairs; unannotated segments remain in the memory bank as retrieval distractors), selects checkpoints on S7–S8 by maximizing accuracy + recall, and evaluates zero-shot on S9–S10 and all other benchmarks.
- **Key hyperparameters**: Default writer, reader, and evaluators all use Qwen3.5-9B (also tested with Qwen3.6-27B). Training uses group size $G=5$, rollout temperature 1.0 (greedy decoding at test time), learning rate $1\times10^{-6}$, clipping ratio $\epsilon_{\mathrm{p}}=0.2$, advantage clip $\kappa=3.0$, KL coefficient $\beta=0.01$, 32 segments per step, and 3 epochs (45 steps/epoch, rebuilding the memory bank and reader traces after each epoch).
- **Compute**: Trained on two 8×H100 80GB nodes (one running verl + vLLM GRPO, one serving 4 frozen evaluator replicas); a full 3-epoch run takes ~25 hours (~360 H100 GPU-hours), plus ~20 GPU-hours for one-time key-fact extraction and initial trace collection.

## Key Experimental Results

### Main Results
Evaluated across four long-horizon egocentric QA benchmarks—SuperMemory-VQA, EgoLifeQA, SuperMemory-LVQA (concatenating all 10 subjects into one bank as cross-subject distractors), and EgoLife-EQA (100 verified multi-day recurring-event questions)—with all replaceable components set to Qwen3.5-9B (Accuracy / Recall in %):

| Method | SuperMemory-VQA (Acc / Rec) | EgoLifeQA (Acc / Rec) | SuperMemory-LVQA (Acc / Rec) | EgoLife-EQA (Acc / Rec) |
|------|------|------|------|------|
| Oracle Context (reference) | 67.58 / 100.00 | 66.20 / 100.00 | 67.58 / 100.00 | 61.00 / 100.00 |
| **Without Writer Training** | | | | |
| Video ReCap | 36.28 / 54.01 | 35.20 / 27.40 | 39.17 / 16.79 | 38.00 / 27.00 |
| EgoRAG | 49.28 / 66.79 | 48.20 / 29.60 | 47.51 / 47.90 | 38.00 / 13.00 |
| Video-RAG | 43.98 / 59.54 | 38.80 / 20.80 | 49.28 / 35.31 | 28.00 / 6.00 |
| VideoARM | 39.33 / 70.23 | 36.00 / 45.60 | 40.93 / 9.35 | 40.00 / 58.00 |
| EGAgent | 43.66 / 48.09 | 34.00 / 21.80 | 41.73 / 26.53 | 26.00 / 16.00 |
| WorldMM | 42.05 / 74.62 | 42.20 / 43.80 | 45.91 / 24.05 | 27.00 / 35.00 |
| **MemLife (Ours)** | **56.50** / 80.53 | **52.80** / 48.40 | **56.18** / 46.18 | **52.00** / 44.00 |
| **MemLife-V (Ours, +video)** | **57.78** / **84.35** | **53.20** / **50.20** | **57.95** / **48.47** | 50.00 / 45.00 |
| **With Writer Training** | | | | |
| EgoButler (EgoGPT-7B) | 36.92 / 49.05 | 44.00 / 25.00 | 38.68 / 36.64 | 34.00 / 18.00 |
| VST (VST-32B) | 37.56 / 56.87 | 33.60 / 3.40 | 31.94 / 0.00 | 36.00 / 5.00 |
| TaskMem (TaskMem-30B) | 50.88 / 65.08 | 46.20 / 40.20 | 47.83 / 29.96 | 35.00 / 22.00 |
| M3-Agent | 43.18 / 31.87 | 30.40 / 7.80 | 43.02 / 10.50 | 34.00 / 4.00 |
| **MemLife + MemOpt (Ours)** | **60.35** / 81.49 | **56.60** / 50.60 | **58.91** / 43.13 | **57.00** / 41.00 |
| **MemLife-V + MemOpt (Ours)** | **60.83** / **83.78** | **57.60** / **53.00** | **61.96** / **49.62** | **57.00** / 43.00 |

In terms of runtime efficiency (Appendix E), MemLife uses only **0.68 MB/h** (SuperMemory-VQA) and **0.67 MB/h** (EgoLifeQA) of persistent storage—roughly 31–33× smaller than EGAgent (21.50 / 22.20 MB/h) and far below EgoRAG (4.98 / 5.49 MB/h)—while achieving the fastest average reading latency at **13.1 s / 20.7 s** per question.

### Ablation Study
Ablation over writer supervision signals, faithfulness granularity, and reward aggregation on in-domain SuperMemory-VQA and out-of-domain EgoLifeQA (Qwen3.5-9B):

| Config (Supervision / Aggregation) | SuperMemory-VQA (Acc / Rec) | EgoLifeQA (Acc / Rec) | Note |
|------|------|------|------|
| None (Zero-shot MemLife) | 56.50 / 80.53 | 52.80 / 48.40 | baseline |
| Teacher imitation (Qwen3.6-27B) | 57.78 / 83.59 | 53.00 / 49.00 | modest in-domain gain, flat OOD |
| Final-answer accuracy reward | 57.46 / 79.01 | 52.60 / 47.80 | noisy credit, slight OOD drop |
| Retrievability only (R) | 53.45 / 82.63 | 54.40 / 53.20 | higher recall but -3.05% in-domain Acc |
| Retrievability + Informativeness (R + I) | 60.03 / 84.35 | 51.40 / 47.60 | strong in-domain, degrades OOD |
| Sequence-level Faithfulness + Additive | 58.75 / 83.78 | 55.00 / 46.40 | coarse grounding lags OOD |
| Token-level Faithfulness + Additive | 58.91 / 81.68 | 56.00 / 49.40 | localized grounding improves OOD |
| **Full FIRM (Token-level + Multiplicative)** | **60.35** / 81.49 | **56.60** / 50.60 | best accuracy in-domain and OOD |

Component ablations of MemLife itself (Table 6) show that progressively adding entity grounding and first-person narration raises SuperMemory-VQA accuracy from 52.33% → 54.09% → 56.50% zero-shot (and 56.98% → 59.87% → 60.35% with MemOpt), while adding time anchoring and chronological ordering to the reader lifts EgoLifeQA accuracy with MemOpt from 51.80% → 54.00% → 56.60%.

### Key Findings
- **Faithfulness anchors out-of-domain generalization**: Training with retrievability and informativeness alone reaches 60.03% on SuperMemory-VQA but drops EgoLifeQA from 52.80% to 51.40%; adding token-level faithfulness lifts EgoLifeQA to 56.60% (+5.20%), showing that suppressing hallucinations prevents overfitting to the training distribution.
- **Strong memories transfer across backbones, phrasing, and memory systems without revisiting raw video**: Enabling raw video access (MemLife-V) yields only modest gains (+0.4–1.8%, and -2.0% on EgoLife-EQA). MemOpt consistently improves Qwen3.6-27B writers/readers, generalizes across model families (Gemma4-31B, Gemini3.5-Flash), holds up under third-person and neutral question rewrites, and transfers directly when optimizing EgoRAG's writer.
- **Optimizing the writer generalizes better than optimizing the reader**: In Appendix H, RL-trained readers boost in-domain SuperMemory-VQA to 61.00%–66.13% but drop out-of-domain EgoLifeQA accuracy to 49.80%–51.40% by overfitting to short-history single-search habits. Writer-only MemOpt achieves the best OOD accuracy (56.60%) while also reducing average reader rounds on EgoLifeQA from 3.32 to 2.99.
- **Data-scarce visual detail categories remain vulnerable**: Category breakdowns (Table 2) reveal huge MemOpt gains on Conversational Memory (+16.26%) and Intent Recall (+10.75%), but a drop on Visual Recall (44.12% → 39.22%), directly reflecting its scarce supervision (only 236 training question–segment pairs, 7.7% of the total).

## Highlights & Insights
- **Information-theoretic decoupling of writer rewards**: Decomposing QA uncertainty loss via conditional mutual information cleanly isolates writing loss and recall loss while exposing why hallucination entangles with reasoning error in end-to-end NLL, giving principled justification for FIRM instead of heuristic reward shaping.
- **Low-cost token-level grounding via same-backbone self-verification**: Exploiting the asymmetry that verifying a candidate against source frames is easier than generating from scratch, MemOpt localizes unsupported tokens with a single forward pass of the frozen initial writer—a trick readily transferable to long-document summarization, RAG context compression, and multimodal caption de-hallucination.
- **Epoch-level reader trace caching and replay**: Freezing agentic search/fetch traces per epoch and replaying them after single-entry replacement captures realistic query-rewriting competition (+2.73% over raw-question search proxy) while eliminating expensive, high-variance online multi-turn rollouts during RL.
- **High-fidelity flat episodes beat heavy scene graphs**: Controlled comparisons against EGAgent (Table 12) show that building an entity graph while discarding raw captions for the reader severely hurts accuracy; letting an agent directly read entity-grounded, chronologically sorted text episodes is both 30× more compact and far more accurate.

## Limitations & Future Work
- **Shared-backbone evaluator blind spots and first-token attribution**: Because the faithfulness evaluator uses the same backbone as the writer, systematic visual recognition errors shared by that model cannot be caught; moreover, prefix teacher forcing concentrates penalties on the first token of a hallucinated span, motivating span-level credit assignment.
- **Sensitivity to training question distribution**: Performance regression on under-represented Visual Recall questions (e.g., dropping a microwave brand name "Frigidaire") indicates that MemOpt depends on balanced evidence coverage, calling for attribute-focused synthetic training pairs or balanced sampling.
- **No cross-segment consolidation or robust joint reader training**: Storing every 30-second clip permanently scales linearly, which over multi-year lifelogs will still require periodic consolidation or deduplication; additionally, preventing reader RL from overfitting under long-horizon distribution shift remains open.

## Related Work & Insights
- **vs EgoRAG / EgoButler (Yang et al., 2025)**: EgoRAG builds clip/hour/day hierarchical summaries with single-shot retrieval, and EgoButler fine-tunes EgoGPT for captioning and QA. MemLife avoids hierarchical abstraction loss via independent entity-grounded first-person episodes and multi-round time-indexed reading, outperforming both even without training, and MemOpt further improves EgoRAG's own writer.
- **vs EGAgent (Rege et al., 2026) & WorldMM (Yeo et al., 2026)**: Both maintain explicit entity or multiscale episodic/semantic graphs and revisit raw video at query time at high storage and latency cost (EGAgent takes 22 MB/h and 230 s/question). MemLife achieves 10–20 points higher accuracy with ~30× less storage and ~10× faster reading by operating directly on well-curated text episodes.
- **vs VST (Guan et al., 2026) / TaskMem (Zou et al., 2026) / M3-Agent (Long et al., 2026)**: Prior trained memory systems rely on teacher distillation (M3-Agent) or end-to-end answer/preference RL (VST, TaskMem) and struggle to transfer to long OOD histories like EgoLifeQA. MemOpt optimizes only the writer with decoupled FIRM rewards and beats all three—both their larger released 30B/32B checkpoints and controlled Qwen3.5-9B reproductions trained on the exact same data.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Clean information-theoretic decomposition and the first systematic demonstration that decoupled multi-granular RL on the memory writer alone yields strong, transferable long-horizon video QA gains.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 4 long-horizon benchmarks, 10 baselines, controlled reproductions, cross-scale/cross-family backbones, human faithfulness verification, and storage/latency profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Tight narrative linking motivation, theory, system design, and ablations, with candid qualitative analysis including failure modes.
- Value: ⭐⭐⭐⭐⭐ Delivers a practical, low-storage (<0.7 MB/h), video-free, and system-transferable recipe for long-term wearable AI memory.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Long-RVOS: A Comprehensive Benchmark for Long-term Referring Video Object Segmentation](../../CVPR2026/video_understanding/long-rvos_a_comprehensive_benchmark_for_long-term_referring_video_object_segment.md)
- [\[ICML 2026\] Video-MTR: Reinforced Multi-Turn Reasoning for Long Video Understanding](../../ICML2026/video_understanding/video-mtr_reinforced_multi-turn_reasoning_for_long_video_understanding.md)
- [\[CVPR 2025\] Holmes-VAU: Towards Long-term Video Anomaly Understanding at Any Granularity](../../CVPR2025/video_understanding/holmes-vau_towards_long-term_video_anomaly_understanding_at_any_granularity.md)
- [\[CVPR 2026\] Question-guided Visual Compression with Memory Feedback for Long-Term Video Understanding](../../CVPR2026/video_understanding/question-guided_visual_compression_with_memory_feedback_for_long-term_video_unde.md)
- [\[CVPR 2026\] Progressive Cross-Modal Causal Intervention for Long-Term Action Recognition](../../CVPR2026/video_understanding/progressive_cross-modal_causal_intervention_for_long-term_action_recognition.md)

</div>

<!-- RELATED:END -->

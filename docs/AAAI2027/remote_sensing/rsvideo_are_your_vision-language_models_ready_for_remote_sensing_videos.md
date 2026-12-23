---
title: >-
  [Paper Note] RSVideo: Are Your Vision-Language Models Ready for Remote Sensing Videos?
description: >-
  [AAAI 2027][Multimodal VLM][Remote-Sensing Video] RSVideo benchmarks evidence-grounded video QA and improves open-weight backbones with evidence supervision and background compression.
tags:
  - AAAI 2027
  - Multimodal VLM
  - Remote-Sensing Video
  - Visual Question Answering
  - Spatiotemporal Evidence
  - Background Compression
  - Reinforcement Learning
content_hash: 403ceb152a0213ab
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/remote_sensing/rsvideo_are_your_vision-language_models_ready_for_remote_sensing_videos/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/remote_sensing/rsvideo_are_your_vision-language_models_ready_for_remote_sensing_videos/) for clean math rendering, diagrams, and cross-venue search.

# RSVideo: Are Your Vision-Language Models Ready for Remote Sensing Videos?

**Conference**: AAAI 2027 (acceptance author-reported only)  
**arXiv**: [2608.02039](https://arxiv.org/abs/2608.02039)  
**Paper**: [Project page](https://HongjieZhou0329.github.io/RSVideo)  
**Area**: Remote Sensing  
**Keywords**: remote-sensing video, visual question answering, spatiotemporal evidence, background compression, reinforcement learning  
**Web**: [https://en.papernotes.org/AAAI2027/remote_sensing/rsvideo_are_your_vision-language_models_ready_for_remote_sensing_videos/](https://en.papernotes.org/AAAI2027/remote_sensing/rsvideo_are_your_vision-language_models_ready_for_remote_sensing_videos/)  

## TL;DR
RSVideo uses a five-choice benchmark on continuous remote-sensing footage to diagnose missing visual evidence, then trains models with evidence supervision and compression under a fixed visual budget, reaching 40.64% accuracy in the open-weight backbone comparison on RSVideo-Bench.

## Background & Motivation
A remote-sensing image can show a river channel and its banks, but cannot tell whether a change on the water surface persists or lasts only a moment. Observations taken days apart cannot recover that second-by-second development either. Benchmarks built from conventional footage can test temporal reasoning, but do not directly test whether a model can find subtle changes in overhead imagery and interpret them with reference to banks, roads, or other structures. In Figure 1, representative models average 69.7% on Video-MME and 29.0% on RSVideo-Bench. This comparison describes the two benchmarks without controlling for differences in their question distributions.

Sending all visual tokens to the language model spends much of the input budget on repetitive background. Retaining only the regions with the strongest changes poses the opposite problem: it can remove the scene references needed to interpret those changes. Answer accuracy alone also cannot reveal whether a model saw the evidence or guessed from biases in the options. The authors therefore combine continuous clips, five-choice questions, and checkable spatiotemporal annotations, then use those annotations to supervise how the visual budget is allocated. **Core Idea: ask the model to report both its answer and the relevant times and regions, while reserving space for useful scene context when compressing the video.**

## Method

### Overall Architecture
RSVideo-10K defines the data and evaluation protocol: RSVideo-Instruct is used for training and validation, and RSVideo-Bench is the fixed test set. RSVideo starts with evidence-aware supervised fine-tuning on full visual sequences and evidence tags, then enables spatiotemporal evidence focusing and sparse background compression. Evidence-aware rewards are used for policy optimization during training only.

At inference time the input is a continuous clip and a question with answer choices; the output is an answer with an evidence tag specifying temporal indices and spatial cells, not a new remote-sensing image. Solid arrows show the sparse inference path, while dashed arrows show initialization and reward dependencies during training. Annotations are not inference inputs.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    V["Video and question"] --> F["Spatiotemporal<br/>evidence focusing"]
    F --> C["Sparse background<br/>compression"]
    C --> O["Answer and evidence tag"]
    D["Data and evaluation<br/>protocol"] -.->|Training annotations| S["Evidence-aware<br/>supervised fine-tuning"]
    V -.->|Full sequence| S
    S -.->|Initialization| F
    D -.->|Training annotations| R["Evidence-aware rewards"]
    O -.->|Training trajectories| R
```

### Key Designs

**1. Data and evaluation protocol: separate answers from evidence**

RSVideo-10K draws on 8 public UAV and satellite video sources and comprises 4,629 audited clips, 17.02 hours of footage, and 1,473,150 decoded frames. Clip counts differ from question counts: one clip can support several questions, producing 10,773 five-choice questions, of which 8,042 are for training or validation and 2,731 for fixed testing. Across the dataset, 4,638 questions have additional spatiotemporal evidence annotations; the main text does not say that all questions have them. Counting footage by clip rather than by question prevents counting the same segment multiple times.

The test set separates perception (653 questions) from reasoning (2,078 questions). The full taxonomy has 7 capability groups, 17 tasks, and 26 fine-grained leaves. Identifying a scene type is a perception task; determining how a whole scene changes is a reasoning task. Group scores expose differences that overall accuracy can hide. The choices include easily confused descriptions, and some questions offer an “insufficient evidence” option when the footage does not support a reliable judgment. Three domain experts participated in annotation, independent verification, and adjudication; models only assisted with consistency checks. This makes the annotations checkable, but does not validate how reliably models abstain in real civilian settings.

**2. Evidence-aware supervised fine-tuning: learn how to report evidence first**

Training solely on the correct choice does not require the model to identify a supporting frame or connect local evidence to the wider scene. Evidence-aware supervised fine-tuning (E-SFT) retains the full visual sequence and teaches the model to attach a compact evidence tag containing temporal positions and coarse spatial cells to its answer. Sparse compression is not yet active, so premature token removal cannot deprive the initial policy of the cues it is learning to report.

This initialization teaches a parseable output convention and the association between question, evidence, and answer. It does not require a detailed written explanation. A grid cell is coarser than a pixel: it provides a place to inspect in the footage but does not establish that the model used it internally.

**3. Spatiotemporal evidence focusing: support weak local cues with regional evidence**

The model extracts patch tokens from sampled frames and projects them into the language model's embedding space. It also encodes and pools the question. Visual self-attention supplies global saliency, cross-modal similarity supplies question relevance, and local spatiotemporal inconsistency supplies a change signal. These signals are normalized per video and combined with weights. In civilian environmental QA, a salient region need not be relevant, and a real change may appear in only a few frames, so none of these signals alone is enough for ranking.

RSVideo first combines saliency, question relevance, and temporal change, then adds a score aggregated over a coarse spatiotemporal cell back to each visual token. Weak cues distributed across nearby patches can thus reinforce one another within the same time and region instead of having to rank highly on their own. Figure 4 and Eqs. (1)–(3) describe these two levels of scoring; the precise component definitions are deferred to Appendix D.1.

**4. Sparse background compression: preserve scene references without keeping every patch**

The default visual budget is 40% of input visual tokens, rounded and floored at 2. An allocator uses the question and score distribution to choose the fraction of this budget assigned to background slots. Training samples the fraction from a predicted Beta distribution; inference uses its mean. Let $B$ be the budget, $\gamma$ the background fraction, $M$ the number of background slots, and $K$ the number of retained evidence tokens:

$$
M=\operatorname{clip}(\operatorname{round}(\gamma B),1,B-1),\qquad K=B-M.
$$

The $K$ highest-scoring tokens are retained in their original spatiotemporal order. The remaining tokens are compressed into background slots by cross-attention with $M$ question-conditioned queries. The language model sees retained tokens, background slots, and question tokens rather than losing all low-scoring tokens. For instance, a riverbank may provide context for a local change on the water. The mechanism can retain that context, but the paper does not measure riverbank recovery. The 40% refers to the visual token budget at the language-model input, not a 60% reduction in total computation: encoding, scoring, and pooling still take work.

**5. Evidence-aware rewards: constrain the output tag and the visual budget separately**

For each training trajectory, the answer reward checks whether the model selected the correct option. The spatiotemporal evidence alignment reward measures what fraction of annotated temporal positions and spatial cells the tag covers. It averages the two coverage scores if both annotation types are available, or uses the available score otherwise. This is coverage relative to the annotation set, not precision. Broader predictions can increase hits, so the overall return also penalizes overly broad tags.

The background compression reward measures how much material outside the annotated evidence is routed to compression, and favors summarizing more residual tokens with fewer background slots. The extra rewards and cost term apply only when the answer is correct and the tag can be parsed. The authors optimize the policy with Group Relative Policy Optimization (GRPO). The alignment reward constrains what the model reports as evidence, while the compression reward constrains what goes to the compression branch. Neither establishes that the retained evidence causally determined the answer.

## Key Experimental Results

### Main Results
The excerpt from Table 2 shows five-choice accuracy (%) on RSVideo-Bench. Gains are in percentage points. Direct inference does not use this training scheme; standard SFT and E-SFT fine-tune without and with explicit evidence tags, respectively.

| Backbone | Direct inference | Standard SFT | E-SFT | RSVideo | Gain over direct inference (pp) |
|---|---:|---:|---:|---:|---:|
| Qwen3-VL-4B | 25.46 | 27.53 | 29.86 | 33.56 | 8.10 |
| InternVL3.5-14B | 28.36 | 30.52 | 33.31 | 37.37 | 9.01 |
| Qwen3.6-27B | 35.30 | 35.92 | 36.78 | 40.64 | 5.34 |
| Qwen3-VL-235B | 33.62 | 35.67 | 37.21 | 40.49 | 6.87 |

Table 2 compares training strategies on 26 open-weight backbones. RSVideo outperforms the listed alternatives on each, including outcome-only GRPO, T-GRPO, and GSPO. On Qwen3.6-27B, the strongest listed baseline is GSPO at 38.47%, not direct inference at 35.30%. The gain over the strongest baseline on that backbone is therefore 2.17 percentage points, distinct from the 5.34-point gain over direct inference.

### Ablation Study
The results below are from Table 3 on Qwen3.6-27B (%). Every row starts from E-SFT. TH checks whether the predicted temporal index overlaps the annotated frame or window; RH checks whether the predicted spatial cell overlaps the annotated region. SER is the accuracy of the spatiotemporal evolution reasoning group.

| Config | Overall accuracy | SER | TH | RH |
|---|---:|---:|---:|---:|
| E-SFT only | 36.78 | 31.41 | 50.4 | 47.4 |
| Add answer reward | 36.90 | 32.12 | 51.2 | 48.3 |
| Answer + spatiotemporal alignment rewards | 38.85 | 33.90 | 55.4 | 52.8 |
| Answer + background compression rewards | 39.10 | 31.42 | 52.1 | 53.9 |
| All three rewards | 40.64 | 35.79 | 57.4 | 54.8 |

### Key Findings
- On Qwen3.6-27B, the full reward raises accuracy from 36.90% with the answer reward alone to 40.64%, and temporal hit rate from 51.2% to 57.4%.
- Adding spatiotemporal alignment alone raises temporal hit rate by 4.2 percentage points over the answer-only setting. Adding background compression alone raises spatial hit rate by 5.6 points but lowers SER by 0.70 points. Overall gains from compression do not imply that every kind of temporal reasoning improves.
- In Figure 3, scene perception and complex-environment reasoning fare relatively well, while spatiotemporal evolution and consistency reasoning remain weaker. This is a group-level diagnosis; the main text does not separately report accuracy for environmental observation or aggregate traffic-flow analysis.

## Highlights & Insights
- **Annotations can support both training and auditing.** The same temporal and grid annotations supervise the output and help distinguish correct answers from evidence hits at evaluation time. Reporting both is more informative than treating a correct answer as proof that the model understood the clip.
- **The total budget is fixed, but its split between evidence and background can change.** If the question depends on a scene reference, background slots can retain relevant context; more local questions may leave more capacity for detail. This is worth testing for aggregate civilian environmental video QA against a fixed allocation at the same budget.

## Limitations & Future Work
- The local cache contains the main text and references only. The data licensing and construction details (Appendices A–B), the implementation of scoring, allocation, and training (Appendix D), and the complete benchmark comparison (Appendix E.1) were not independently checked. This note uses only results visible in the main text.
- Fixed five-choice QA does not establish open-ended environmental description ability. Separate temporal and spatial hits also need not point to the same valid evidence. Aggregate environmental observation tasks could add joint spatiotemporal hits and measure how answers change when annotated evidence is removed.
- The 40.64% maximum is an open-weight backbone result under the fixed protocol in Table 2, not a reliability estimate for deployment across regions or sensors. Future evaluations could test independent sources and report visual encoding cost and end-to-end latency.

## Related Work & Insights
- **vs XLRS-Bench**: Both address local cues that are hard to see in large images. XLRS-Bench primarily tests high-resolution static imagery; RSVideo adds continuous observation and temporal evidence.
- **vs DynamicVL**: DynamicVL tests changes between widely separated urban observations; RSVideo examines short-lived state changes within continuous footage. The two benchmarks ask different temporal questions, so one accuracy cannot substitute for the other.
- **vs Video-MME**: Video-MME supplies a general-video point of comparison, while RSVideo-Bench tests weak spatiotemporal evidence in overhead scenes. The same answer protocol cannot remove differences in content and difficulty.

## Rating
- Novelty: 4/5 — Combines continuous remote-sensing QA, checkable evidence, and a variable allocation for background context.
- Experimental Thoroughness: 4/5 — The backbone comparisons and reward ablation are informative, but the main text does not establish cross-source generalization.
- Writing Quality: 4/5 — The main text separates data, model, and evaluation, leaving some details needed for replication to the appendices.
- Value: 4/5 — Provides a finer diagnosis for civilian remote-sensing video QA than overall accuracy alone.

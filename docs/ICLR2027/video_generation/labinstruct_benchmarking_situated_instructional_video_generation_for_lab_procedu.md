---
title: >-
  [Paper Note] LabInstruct: Benchmarking Situated Instructional Video Generation for Lab Procedures
description: >-
  [ICLR 2027][Video Generation][Instructional Video Generation] Introduces LabInstruct, a 204-task real-laboratory TI2V benchmark with a three-layer procedure-aware evaluation protocol across 8 frontier models, revealing a wide gap between visual plausibility and end-to-end procedural completion.
tags:
  - ICLR 2027
  - Video Generation
  - Instructional Video Generation
  - Video Generation Benchmark
  - Laboratory Procedures
date: 2026-12-19
content_hash: 72b349b47e452df4
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_generation/labinstruct_benchmarking_situated_instructional_video_generation_for_lab_procedu/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_generation/labinstruct_benchmarking_situated_instructional_video_generation_for_lab_procedu/) for clean math rendering, diagrams, and cross-venue search.

# LabInstruct: Benchmarking Situated Instructional Video Generation for Lab Procedures

**Conference**: ICLR 2027  
**arXiv**: [2610.14020](https://arxiv.org/abs/2610.14020)  
**OpenReview**: [https://openreview.net/forum?id=mMigl82L9y](https://openreview.net/forum?id=mMigl82L9y)  
**Area**: Video Generation  
**Keywords**: Video Generation Benchmark, Laboratory Procedures, Situated Instructional Video, Procedural Correctness, Image-to-Video  
**Web**: [https://en.papernotes.org/ICLR2027/video_generation/labinstruct_benchmarking_situated_instructional_video_generation_for_lab_procedu/](https://en.papernotes.org/ICLR2027/video_generation/labinstruct_benchmarking_situated_instructional_video_generation_for_lab_procedu/)  

## TL;DR
LabInstruct introduces a 204-task, two-level real-laboratory benchmark with 3,229 expert-verified checklist items and a three-layer procedure-aware evaluation protocol across 8 frontier image-to-video models, revealing a stark gap between visual plausibility and actual procedural completion (top human pooled Overall score is only 44.3).

## Background & Motivation
Self-driving laboratories (SDLs) are rapidly advancing hypothesis generation, experiment planning, and closed-loop optimization, yet physical execution in real laboratories remains difficult for embodied robots due to diverse instruments, fine-grained manipulations, and workspace-specific constraints. Humans therefore remain the practical bridge between AI-generated plans and the bench, and plain text instructions often leave apparatus placement, tool–object contacts, intermediate states, and temporal ordering ambiguous. Frontier image-to-video (I2V) models such as Wan, MiniMax, and Seedance now make it tempting to synthesize situated instructional demonstrations directly from a workspace image and a natural-language command.

Existing scientific video generation benchmarks (including Physics-IQ, Morpheus, VideoPhy-2, VideoScience-Bench, and Sci-VBench) focus on physical laws or natural phenomena rather than human-executed laboratory procedures in real workspaces, whereas laboratory video datasets such as FineBio and ExpVid target recognition and reasoning over recorded footage rather than generation. Building a genuine procedural generation benchmark has remained difficult for two reasons: clean, unedited, operator-centered lab recordings with unobscured manipulations are scarce, and instructional fidelity cannot be judged by pixel-level similarity to a reference clip. A valid execution need not copy the exact reference trajectory, yet omitting a critical step, reordering dependent actions, or failing to realize the target state renders even a photorealistic video misleading.

Combining multi-source real laboratory recordings with VLM-assisted annotation and human expert verification now makes it feasible to curate grounded specifications and checklists at manageable cost. **Core idea: formulate laboratory instructional video generation as a text-and-image-conditioned procedural communication task, construct the two-level real-world LabInstruct benchmark with trajectory-agnostic instructions, and evaluate end-to-end procedural correctness via a three-layer decoupled protocol multiplying Core Visual Quality, Critical Completion, and binary Scene/Safety validity gates.**

## Method

### Overall Architecture
LabInstruct defines a text-and-image-to-video (TI2V) continuation paradigm: given an initial workspace observation $f_0$ and a natural-language instruction $T$, a generator synthesizes $f_{1:N} = \mathcal{G}(f_0, T; \theta)$ that preserves workspace identity and spatial continuity while executing the required actions in order and reaching the expected observable states. The full benchmark pipeline spans four stages: two-level situated benchmark construction, structured specification and trajectory-agnostic instruction rendering, three-layer procedure-aware evaluation, and cross-evaluator consensus tiering with failure attribution.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Source Real Lab Videos<br/>Bilibili / FineBio / ExpVid / YouTube"] --> B["Two-Level Situated Benchmark<br/>4-Criteria Screening + L1/L2 Segmentation"]
    B --> C["Structured Spec & Trajectory-Agnostic Instruction<br/>Qwen3.6-27B Draft + Human Freeze"]
    C --> D["Target I2V Generator<br/>Conditioned on f0 and Instruction T"]
    C --> E["Three-Layer Procedure-Aware Evaluation<br/>3,229 Checklist Items: Core × Comp × Gates"]
    D --> E
    E --> F["Cross-Evaluator Consensus Tiers & Attribution<br/>VLM + 4-Rater Human Eval → T0/T1/T2"]
```

### Key Designs

**1. Two-Level Situated Benchmark: Grounding Single Steps and Multi-Step Dependencies in Real Labs**

To move beyond synthetic physics scenes, the authors curate 81 real laboratory videos from four complementary sources: Bilibili (61 videos / 163 clips), FineBio (15 / 23), ExpVid (3 / 14), and YouTube (2 / 4). Every candidate video is manually screened against four criteria: Experiment Viewpoint (retaining 67 first-person and 137 nearby-observer operator-centered clips), Laboratory Relevance (real, visually verifiable procedures), Visual Quality (continuous, well-lit footage without cuts or persistent occlusion, with key apparatus visible in the initial frame), and Safety Compliance (excluding hazardous or unprotected operations).

The resulting 204 task clips are organized into two independent complexity strata. Level 1 (Single Experimental Step, 101 tasks) covers 1–3 atomic actions centered on a single operation with a clear visual outcome, using a nominal 4 s generation target (4.5 s reference mean). Level 2 (Short Experimental Task, 103 tasks) involves 4–10 atomic actions with at least one inter-step dependency, requiring sustained temporal ordering and state continuity over a nominal 12 s target (12.7 s reference mean). Tasks span 5 scientific disciplines—Physics (73), Chemistry (51), Biology (44), Agronomy (23), and Materials Science (13)—and 7 multi-label operation domains: Instrument Operations (60), Liquid Handling (59), Solid Handling (42), Container Operations (42), Measurement (33), Filtration/Separation (8), and Heating/Cooling (7).

**2. Structured Spec & Trajectory-Agnostic Instruction: Separating Required Outcomes from Reference Idiosyncrasies**

Treating a reference video as the sole valid trajectory unfairly penalizes alternative valid executions. LabInstruct therefore builds a structured task specification for each clip via Qwen3.6-27B drafting followed by human verification. The specification records stable object IDs and roles, spatial relations, ordered actions (step index, acting hand when relevant, verb, target object, contact type, and observable pre-/post-action states), while stripping out incidental reference behaviors unnecessary for task success.

Once frozen, the verified specification is rendered by Qwen3.6-27B into a standardized natural-language instruction and checked by a human annotator for semantic consistency. The instruction preserves required object identities, action ordering, contacts, and observable state transitions while abstracting away hand preference, exact motion trajectories, and pauses, ensuring generators are judged on procedural compliance rather than trajectory mimicry.

**3. Three-Layer Procedure-Aware Evaluation: Decoupling Visual Quality, Critical Completion, and Validity Gates**

To prevent high visual fidelity from masking omitted steps, DeepSeek-v4-flash generates positively framed, visually verifiable checklist items from the task instruction alone (without seeing reference or generated videos). After deterministic schema checks and domain-expert review, the benchmark freezes 3,229 checklist items (averaging 13.0 items per Level 1 task and 18.6 per Level 2 task). Each item receives a verdict of `Yes`, `No`, or `Unjudgeable` and an expert-assigned importance weight $w_i \in \{1, 0.5, 0.25\}$ for `Critical`, `Standard`, and `Supplementary` items, respectively.

The first layer, **Core Visual Quality**, covers four dimensions: Object Consistency, Action Fidelity, State Correctness, and Physical Plausibility. Within each dimension $d$, both `No` and `Unjudgeable` count as violations ($y_i = 0$), yielding an importance-weighted violation severity $V_d = \sum_{i \in d} w_i (1 - y_i)$ mapped via inverse decay to $S_d = \frac{1}{1 + V_d}$ (adapted from VGI-Bench). The four dimension scores are aggregated via a geometric mean $S_{\mathrm{core}} = (\prod_{d=1}^{4} S_d)^{1/4}$ so a severe failure in one dimension cannot be hidden by high scores elsewhere. The second layer, **Critical Completion**, counts the number $n_c$ of unmet (`No` or `Unjudgeable`) `Critical` items across the four core dimensions and assigns a stepped factor $C(n_c) \in \{1, 0.5, 0\}$ for $n_c = 0, 1, \ge 2$. The third layer enforces **Validity Constraints** on Scene Consistency ($G_{\mathrm{scene}}$) and Visual Safety ($G_{\mathrm{safety}}$) as binary veto gates closed only by an explicit `No` (`Unjudgeable` does not veto). The per-video overall score multiplies all three layers:

$$
S_{\mathrm{overall}} = S_{\mathrm{core}} \cdot C(n_c) \cdot G_{\mathrm{scene}} \cdot G_{\mathrm{safety}}
$$

All reported metrics are computed per video first and then averaged across tasks (rescaled to 0–100), cleanly separating execution quality, essential step completion, and scene/safety validity.

**4. Cross-Evaluator Consensus Tiers & Attribution: Stabilizing Rankings Against Sampling Noise**

Automated evaluation uses GPT-5.6 Sol on 4-FPS sampled video frames, cross-checked against Gemini 3.7 Flash, and validated by full-benchmark human evaluation where four researchers (two M.S., two Ph.D.) rate every generated video blindly using only visible evidence, with disagreements resolved by expert adjudication. Because single-sample generation randomness can shift fine-grained ordering among top models, the authors rank all generators across six views (Human and VLM × Level 1, Level 2, and Overall), average the ranks, and partition models into three consensus tiers (T0, T1, T2) at the two largest adjacent rank gaps, paired with three recurring failure modes: Procedural Omission and Misordering, Incomplete State Realization, and Object Drift.

## Key Experimental Results

### Main Results
Eight models—6 open-weight (Wan 2.2 I2V A14B, LTX 2.3, Cosmos3 Nano, Cosmos3 Super, LingBot Video, MiniMax H3) and 2 commercial (Seedance 2.0, Wan 3.0)—are evaluated at near-480p native resolution under a standardized single-sample protocol. Below are the GPT-5.6 Sol and full human evaluation results alongside consensus tiers:

| Model | VLM L1 ($S_{\mathrm{core}}$ / Comp. / Overall) | VLM L2 ($S_{\mathrm{core}}$ / Comp. / Overall) | VLM Pooled Overall | Human L1 Overall | Human L2 Overall | Human Pooled Overall | Consensus Tier (Mean Rank) |
|-------|-----------------------------------------------|-----------------------------------------------|--------------------|------------------|------------------|----------------------|----------------------------|
| **MiniMax H3** | **82.6** / **58.4** / **53.6** | 77.0 / 45.6 / 39.2 | **46.3** | **49.7** | **39.0** | **44.3** | **T0 (1.33)** |
| **Seedance 2.0†** | 77.9 / 45.5 / 41.9 | 79.6 / **53.3** / **48.2** | 45.1 | 48.5 | 37.7 | 43.0 | **T0 (2.00)** |
| **Wan 3.0†** | 81.6 / 50.9 / 46.2 | **80.3** / 52.9 / 42.7 | 44.4 | 38.8 | 35.8 | 37.3 | **T0 (2.67)** |
| Wan 2.2 | 76.2 / 44.0 / 38.5 | 60.0 / 17.4 / 13.6 | 25.9 | 23.3 | 7.7 | 15.4 | T1 (4.67) |
| Cosmos3 Super | 71.0 / 32.1 / 30.0 | 59.5 / 17.4 / 15.7 | 22.8 | 18.9 | 4.2 | 11.5 | T1 (5.17) |
| LingBot Video | 68.2 / 23.2 / 20.0 | 61.7 / 22.3 / 19.1 | 19.5 | 18.0 | 3.2 | 10.5 | T2 (6.33) |
| LTX 2.3 | 68.8 / 27.2 / 22.1 | 63.2 / 25.2 / 22.1 | 22.1 | 5.3 | 0.7 | 3.0 | T2 (6.83) |
| Cosmos3 Nano | 67.7 / 25.2 / 23.7 | 58.3 / 17.9 / 15.2 | 19.4 | 10.4 | 1.3 | 5.8 | T2 (7.00) |

Note: `†` denotes commercial models; all scores are on a 0–100 scale (higher is better).

### Ablation Study
To validate the benchmark's evaluation protocol, the authors run comprehensive sensitivity analyses across human–VLM agreement, alternative VLM judges, scoring formulations, frame sampling rates, and re-sampling variance:

| Analysis Axis | Variant / Comparison | Key Metrics & Results | Takeaway |
|---------------|----------------------|-----------------------|----------|
| Human–VLM Agreement | Human vs. GPT-5.6 Sol (all 204 tasks) | Pooled Pearson $r=0.980$, Spearman $\rho=0.928$, MAE 9.35, Top-3 Overlap 3/3 | Strong model-level alignment; weaker rank agreement on L2 ($\rho=0.523$) due to VLM leniency on weak models |
| Cross-VLM Robustness | Gemini 3.7 Flash vs. GPT-5.6 Sol | Overall $r=0.923$, $\rho=0.714$; L2 $r=0.968$, $\rho=0.929$ | Score calibration shifts (mean 34.5 vs. 30.7), but the exact same Top-3 group leads |
| Scoring Formulation | Norm. $S_{\mathrm{core}}$ / Relative $\tilde{C}$ / Strict $\hat{C}$ | Identical 8-model ranking under Norm. and Relative; Strict swaps only ranks 7–8 (top score drops to 40.3) | Rankings are robust to core normalization and completion-threshold definitions |
| Sampling Rate | 2 FPS / 4 FPS / 8 FPS | GPT-5.6 Sol mean: 22.6 → 30.7 → 35.2; Gemini mean: 34.5 → 34.5 → 36.3 | 4 FPS balances temporal coverage and cost; Top-3 set is invariant across all FPS |
| Re-sampling (40-task subset) | Single vs. Best-of-3 (T0 models) | MiniMax H3: 55.3→57.8 (+2.5); Seedance 2.0: 52.8→66.8 (+14.0); Wan 3.0: 53.7→64.8 (+11.1) | Fine-grained ordering inside T0 shifts with re-sampling, while T0/T1/T2 tier separation holds |

### Key Findings
- **Procedural completion—not visual realism—is the decisive bottleneck**: Models score high on Object Consistency (up to 95.5 under human eval on L1), Physical Plausibility (up to 93.5), and Scene/Safety validity (mostly 90%+), yet Action Fidelity, State Correctness, and Completion drop sharply on Level 2. Even T0 models reach only 39.3–43.6 human completion on Level 2, while T1/T2 models collapse to 0.9–8.2.
- **VLM judges are noticeably more permissive toward weaker generators**: While GPT-5.6 Sol correlates strongly with human scores after pooling ($r=0.980$), it inflates weaker systems substantially—for instance, LTX 2.3 drops from 22.1 to 3.0 and Cosmos3 Nano from 19.4 to 5.8 under human evaluation. Task-wise pairwise agreement between human and VLM judges is 72.9% (pre-adjudication human–human Fleiss' $\kappa = 0.57$, pairwise agreement 80.7%).
- **Top models exhibit complementary specialization rather than uniform dominance**: MiniMax H3 leads Instrument Operations (56.2), Solid Handling (54.2), Agronomy (52.7), Chemistry (55.6), and nearby-observer views (52.2); Wan 3.0 leads Liquid Handling (35.7), Measurement (60.4), Physics (57.0), and first-person views (44.2); Seedance 2.0 leads Container Operations (54.7), Heating/Cooling (63.1), Biology (31.5), and Materials Science (53.8). Liquid handling and biology remain the hardest categories overall.

## Highlights & Insights
- **Trajectory-agnostic instruction rendering solves reference-overfitting**: By stripping incidental reference behaviors from the structured specification before generating prompts, LabInstruct evaluates procedural correctness without punishing valid alternative hand choices or motion paths.
- **Multiplicative three-layer scoring exposes blind spots in appearance-heavy metrics**: Combining geometric-mean core quality, stepped critical completion, and binary validity gates cleanly separates models that look good from those that finish the job—Wan 3.0 ranks first on raw $S_{\mathrm{core}}$, whereas incorporating completion moves MiniMax H3 to first in Overall.
- **Honest single-sample vs. best-of-three reporting sets a strong benchmark norm**: Rather than overclaiming small single-sample margins, the 40-task re-sampling study reveals that Seedance 2.0 (+14.0) and Wan 3.0 (+11.1) benefit far more from multiple draws than MiniMax H3 (+2.5), motivating consensus tiers that transfer well to other high-variance generative benchmarks.

## Limitations & Future Work
- **Modest scale and source skew**: Because clean, unedited lab footage is scarce, the benchmark contains 81 source videos and 204 short clips, with 61 videos (163 clips) from Bilibili and uneven coverage across disciplines (73 Physics vs. 13 Materials Science) and domains (60 Instrument Operations vs. 7 Heating/Cooling).
- **Single-sample main evaluation and potential data contamination**: The main benchmark evaluates one sample per model–task pair, leaving sampling variance uncharacterized for non-T0 models; moreover, public web videos and existing datasets cannot be audited against closed commercial pretraining corpora.
- **Visual-only scope and non-operational safety gate**: Evaluation inspects only the silent visual track over short procedures (4–12 s), and the visual safety gate catches only visibly unsafe acts rather than certifying real-world laboratory safety. Future work should expand source diversity, incorporate multi-sample confidence intervals, and extend to longer multi-stage protocols.

## Related Work & Insights
- **vs VideoScience-Bench / Sci-VBench**: Those benchmarks evaluate scientific knowledge reasoning and physical/chemical phenomena without real laboratory benches or human-executed procedures; LabInstruct grounds evaluation in real workspace images and paired human reference executions.
- **vs Physics-IQ / Morpheus / VideoPhy-2**: Those focus on controlled physical systems and physical commonsense dynamics, whereas LabInstruct demonstrates that models scoring 90+ on physical plausibility still fail routinely on ordered multi-step manipulations and state realization.
- **vs FineBio / ExpVid**: Those are video understanding and parsing benchmarks for recorded experiments; LabInstruct leverages part of their clean footage alongside multi-discipline web videos to close the loop on instructional video generation.
- **vs GenHowTo / ShowHowTo / AID**: Prior visual instruction generation targets everyday actions or keyframe sequences, whereas LabInstruct raises the bar to causally dependent laboratory operations with object-level state verification and safety constraints.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First real-world benchmark for situated laboratory instructional video generation, paired with a clean three-layer procedure-aware evaluation protocol.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Benchmarks 8 open and commercial models with full 4-rater human evaluation, cross-VLM validation, scoring/FPS sensitivity checks, and best-of-three re-sampling analysis.
- Writing Quality: ⭐⭐⭐⭐☆ Clear structure, formal scoring definitions, and transparent discussion of sampling variance, source skew, and safety boundaries.
- Value: ⭐⭐⭐⭐☆ Provides a high-signal diagnostic benchmark for human-in-the-loop laboratory automation and procedural video generation, though its 204-task scale and platform concentration leave room to grow.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] TiViBench: Benchmarking Think-in-Video Reasoning for Video Generation](../../CVPR2026/video_generation/tivibench_benchmarking_think-in-video_reasoning_for_video_generation.md)
- [\[ACL 2026\] OSCBench: Benchmarking Object State Change in Text-to-Video Generation](../../ACL2026/video_generation/oscbench_benchmarking_object_state_change_in_text-to-video_generation.md)
- [\[ICML 2026\] LocoT2V-Bench: Benchmarking Long-form and Complex Text-to-Video Generation](../../ICML2026/video_generation/locot2v-bench_benchmarking_long-form_and_complex_text-to-video_generation.md)
- [\[ICCV 2025\] Decouple and Track: Benchmarking and Improving Video Diffusion Transformers for Motion Transfer](../../ICCV2025/video_generation/decouple_and_track_benchmarking_and_improving_video_diffusion_transformers_for_m.md)
- [\[ICLR 2027\] Memento: Reconstruct to Remember for Consistent Long Video Generation](memento_reconstruct_to_remember_for_consistent_long_video_generation.md)

</div>

<!-- RELATED:END -->

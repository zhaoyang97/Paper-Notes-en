---
title: >-
  [Paper Note] Memoria: Memory-Augmented Test-Time Prompt Repair for Compositional Video Generation
description: >-
  [AAAI 2027][Video Generation][Prompt Repair] Memoria uses localized diagnosis and cross-sample repair memory to improve temporal composition with frozen video generators.
tags:
  - AAAI 2027
  - Video Generation
  - Compositional Video Generation
  - Prompt Repair
  - Repair Memory
content_hash: 13db8b610a1dd2ff
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/video_generation/memoria_memory-augmented_test-time_prompt_repair_for_compositional_video_generat/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/video_generation/memoria_memory-augmented_test-time_prompt_repair_for_compositional_video_generat/) for clean math rendering, diagrams, and cross-venue search.

# Memoria: Memory-Augmented Test-Time Prompt Repair for Compositional Video Generation

**Conference**: AAAI 2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.01465](https://arxiv.org/abs/2612.01465)  
**Area**: Video Generation  
**Keywords**: compositional video generation, test-time prompt repair, temporal diagnosis, repair memory  
**Web**: [https://en.papernotes.org/AAAI2027/video_generation/memoria_memory-augmented_test-time_prompt_repair_for_compositional_video_generat/](https://en.papernotes.org/AAAI2027/video_generation/memoria_memory-augmented_test-time_prompt_repair_for_compositional_video_generat/)  

## TL;DR

Memoria first localizes the events a frozen video generator failed to render, then uses repair rules accumulated across samples to decide whether to rewrite the prompt and regenerate, raising overall transition completion on TC-Bench to 52.27% for text-to-video and 21.83% for image-to-video.

## Background & Motivation

A video can get both endpoints right and still get the transition wrong. A pond that should thaw between morning and noon, for instance, might start frozen and end liquid but show water appearing all at once. Even with the same intent, rephrasing a request can change how well the generator renders actions, entities, and their order. Prompt enhancement methods such as VPO and SCMAPR can improve the instructions sent to the model, but feedback confined to the text cannot identify which event failed in the video or whether a rewrite violated another requirement.

Test-time critique methods such as VISTA can inspect a video before revising its prompt, but solving each request independently means trying again whenever a similar defect recurs. Simply saving prompts that worked is not enough: similar requests may produce different failures, and the same failure can recur under very different wording. Inspecting only the repaired video can also misclassify an event that was already complete, or a rewrite that looks better only because it dropped an original requirement.

**Core idea: use the first generation to expose the actual failure, then condense localized before-and-after evidence into rules that apply when a future video fails under similar conditions.**

## Method

### Overall Architecture

Memoria takes the user's prompt and, for image-to-video (I2V), a reference image. An initial rewriter produces a generator-facing prompt, and the frozen generator renders the first video. Agentic Diagnosis identifies actionable failures, and Condition-Matched Repair decides whether to regenerate; the first video is kept if there is no actionable failure or, at inference time, no eligible rule. On a separate exploration set, repaired videos undergo a second diagnosis so that Comparative Experience Induction and Contradiction-Aware Consolidation can build the repair memory. Deployment reads that memory without writing back test experiences.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input → Initial rewrite<br/>→ First video"] --> B["Agentic Diagnosis"]
    B -->|No actionable failure| V["Keep first video"]
    B -->|Actionable failure| C["Condition-Matched Repair"]
    C -->|No repaired prompt| V
    C -->|Repaired prompt| D["Regenerated video"]
    D -.->|Exploration only: rediagnose and pair| E["Comparative<br/>Experience Induction"]
    E -.-> F["Contradiction-Aware<br/>Consolidation"]
    F -.->|Write rules to memory; read only at deployment| C
```

### Key Designs

**1. Agentic Diagnosis: localize failures to events and time windows**

The structural tier uses ReferenceStoryGrounder to extract the required events and their temporal structure from the original prompt, as well as subject and object anchors from the I2V reference image. VideoMap aligns video segments with candidate events, and BaseJudge gives coarse quality scores. The prompt sent to the model helps explain the output but cannot redefine success: an action omitted from the rewrite is still required if it appeared in the original request.

The controller directs the frame budget to windows where more evidence may change the judgment, rather than continuing to sample uniformly. A story-event probe checks whether an event is complete, partial, missing, incorrect, or uncertain. A motion probe checks magnitude, direction, and smoothness; I2V adds a condition-consistency probe for reference drift. The fused report records the affected dimension, time window, failure type, severity, confidence, and visual evidence. A failure only advances if it is tied to a required event, has a localized time window, and meets $\rho s \ge \delta$, where $\rho$ is confidence, $s$ is severity, and $\delta=0.25$ in the experiments. Completed, uncertain, and unlocalized findings do not trigger repair.

**2. Condition-Matched Repair: let the observed failure determine whether to regenerate**

At inference time, the system rewrites the prompt only when an actionable diagnosed failure matches a deployed rule with sufficient evidence; otherwise, it keeps the first video. Matching considers the rule's conditions and failure type rather than superficial similarity to a user's prompt. The deployed memory is compact enough to place directly in the repairer's context without a separate retriever. The repairer ranks rules by exact failure-type match, then evidence count, using rule confidence only to break ties. Positive rules recommend reusable wording strategies, while negative rules identify directions to avoid; compatible rules of both types can apply together.

Exploration can attempt repairs for actionable failures without a matching rule, so an empty memory can collect its first experiences. Deployment does not experiment with unseen conditions. If a repaired prompt is returned, the system regenerates with the same seed and returns the new video without a second test-time critique or best-of-two selection. That keeps deployment costs down, but a rule match does not guarantee a better video.

**3. Comparative Experience Induction: record what the complete rewrite improves and what it harms**

During exploration, the before-and-after videos share a seed and diagnostic configuration. The comparative judge aligns reports by event, quality dimension, and time window, then checks the original intent. A target improvement without reliable non-target degradation or intent loss is positive; a worse target, a reliable side effect, or lost intent is negative. Unchanged outcomes, unclear trade-offs, contradictory probes, and insufficient evidence are mixed. Smoother motion, for instance, is not automatically a success if the subject no longer matches the reference.

Each staged experience records the condition, failure type, recommended or discouraged direction, visible change, and rationale. Pairing removes some variation from independently sampled initial noise, but cannot disentangle wording changes made together. The evidence therefore concerns the composite rewrite direction, not the causal effect of any individual phrase.

**4. Contradiction-Aware Consolidation: deploy only repeatedly supported directions**

The consolidator compares conditions and failure types before summing evidence for experiences that support the same direction. If similar conditions yield opposite directions, it narrows applicability when those conditions distinguish the subcases. Otherwise, evidence count determines priority, confidence breaks count ties, and an exact tie stays mixed. Losing and unresolved evidence stays staged; mixed evidence is retained for later checks but cannot become a deployed direction or remove an existing rule. Absorbed or promoted experiences leave active staging so the same observation cannot inflate a rule repeatedly.

The experiments consolidate every 64 exploration rollouts and keep at most 32 deployed rules, considering both failure-type coverage and support. A rule needs at least 5 direction-consistent observations. A prompt has only 4 exploration rollouts, and each can contribute at most one observation to a given rule, so no single prompt can make it deployable. Each frozen generator needs its own memory: the cross-backbone experiment reused exploration prompts, not existing rules.

### A Worked Example

The frozen-pond case in Appendix A.1 explains why diagnosis comes first. A global judgment based on 25 uniformly sampled frames misses the brief moment when liquid water suddenly spreads over the snow. The local probe samples more densely in the suspected window and identifies a failure in the melting process, rather than a mismatch at either endpoint.

The following illustrates the mechanism; the paper does not publish this sample's full repair trace. Suppose an exploratory rewrite makes the intermediate states explicit. After regeneration, the judge still needs to check whether the thaw now unfolds continuously and whether the scene and other requirements remain intact. The direction becomes eligible for deployment only after several trajectories support it under similar conditions. A new video containing ice alone would not activate the rule without a matching diagnosed transition failure.

## Key Experimental Results

### Main Results

TC-Bench's Transition Completion Ratio (TCR) measures the share of videos that pass every transition-related assertion. TC-Score gives partial credit: in T2V it averages assertion pass rates, while in I2V it weights the non-consistency assertion score and a piecewise-mapped adjacent-frame CLIP consistency score by two-thirds and one-third, respectively. StoryEval counts an event only if all 3 strict judgments pass. Exploration and testing use separate prompt sets. The overall results below come from main-text Tables 1–4 and Appendix Table 7, with the comparator selected per metric.

| Benchmark / Generator | Metric | Comparator | Memoria | Absolute difference |
|---|---|---|---:|---:|
| TC-Bench T2V / LTX-2.3 | TCR | VISTA 44.76% | 52.27% | +7.51 percentage points |
| TC-Bench T2V / LTX-2.3 | TC-Score | VISTA 0.844 | 0.873 | +0.029 |
| TC-Bench I2V / LTX-2.3 | TCR | SCMAPR 17.33% | 21.83% | +4.50 percentage points |
| TC-Bench I2V / LTX-2.3 | TC-Score | VISTA 0.661 | 0.710 | +0.049 |
| StoryEval T2V / LTX-2.3 | Event completion rate | VISTA 66.3% | 69.6% | +3.3 percentage points |
| TC-Bench T2V / HunyuanVideo-1.5 | TCR | VISTA 23.86% | 36.93% | +13.07 percentage points |

With LTX-2.3, overall TC-Bench TCR improves on the leading comparator by 16.8% in T2V and 26.0% in I2V. The 26.0% figure should not be paired with the interval in Appendix F, which compares I2V results with VISTA rather than SCMAPR.

### Ablation Study

The TC-Bench T2V results below are from Table 5. The no-memory variant removes exploration, experience induction, consolidation, and memory-based activation, but can still attempt one memory-free repair for an actionable failure. It does more than remove a few lines of context.

| Configuration | TCR | TC-Score | Change |
|---|---:|---:|---|
| Full Memoria | 52.27% | 0.873 | Complete condition-matched pipeline |
| Without Agentic Diagnosis | 44.97% | 0.845 | Matched-budget holistic vision-language model judgment |
| Without structured Experience Induction | 45.60% | 0.853 | Use free-form summaries |
| Without Repair Memory | 31.42% | 0.779 | Single-sample diagnosis and repair |
| No Contradiction Handling | 42.70% | 0.845 | Consolidate by evidence count alone |
| Shuffled Memory | 29.00% | 0.766 | Keep size and format; shuffle condition–direction pairings |
| Without Initial Rewriter | 15.20% | 0.682 | Generate the first video directly from the user prompt |
| Only Initial Rewriter | 31.51% | 0.769 | Return the first video directly |

### Key Findings

- On TC-Bench T2V, overall TCR is 52.27% for Memoria and 44.76% for VISTA, with a paired prompt-bootstrap 95% confidence interval of [4.50, 10.59] percentage points for the difference. The I2V Object TCR interval against VISTA is [-0.55, 4.96] percentage points, so that subcategory does not establish an improvement.
- Shuffled memory yields lower TCR than no memory, suggesting that supplying extra context is not enough and that incorrect condition–direction pairs can interfere with repair. Removing initial rewriting causes the largest drop, but it changes the pipeline's starting point and does not isolate independent contributions.
- In a blind evaluation on 120 T2V prompts, overall preference vote shares are 54.7% for Memoria, 28.1% for VISTA, and 17.2% for ties. On VBench, T2V dynamic degree increases from 0.406 to 0.566, but I2V aesthetics falls from 0.530 to 0.513; quality dimensions do not all move in the same direction.
- Across the 150 T2V samples in Figure 4, diagnostics use a median of 24 frames, with a range of 18–40. Figure 5 shows an overall but non-monotonic increase in held-out performance with exploration in both modalities; this does not establish that an extra test-time repair helps any given input.

## Highlights & Insights

- The first video is both an output candidate and a probe of the generator. Identical user intent need not produce identical defects; observing the video first makes the memory key more relevant to the repair decision.
- Separating staging from deployment preserves inconclusive outcomes without feeding them directly into inference. Other generation tasks with observable outputs could record the effects of composite edits by verification dimension, then decide when to recommend them instead of pasting past prompts into context.

## Limitations & Future Work

- Switching to HunyuanVideo-1.5 requires rebuilding memory. This shows that the framework works with a different backbone, not that rules transfer directly. The reported setup uses 896 exploration prompts per modality; the deployment call counts in Appendix B exclude that upfront work.
- Appendix B reports 1 video generation for the retain path and 2 for the repair path, compared with 10 for VISTA. These counts are not measured end-to-end latency and do not imply that diagnosis is free. Limited local evidence, incorrect condition matching, or generator distribution shift could all make deployed rules unreliable.
- A useful follow-up would report held-out activation rates per rule, success rates after activation, and missed repairs among cases left unchanged. Testing repairs across several generation seeds could also help separate gaps in rule coverage from diagnostic errors.
- Appendix F's reported per-category sample counts differ from the fixed split counts in Appendix H. The main text does not reconcile the bootstrap strata with those counts, so the note does not derive additional stratified statistics.

## Related Work & Insights

- **vs SCMAPR**: SCMAPR verifies semantics and self-corrects on the prompt side, without first observing a video at deployment. Memoria pays for first-video diagnosis in exchange for repair decisions grounded in observed failures.
- **vs VISTA**: Both inspect video before rewriting, but VISTA compares multiple candidates within the current request. Memoria amortizes the search over exploration and regenerates only once, when warranted, at deployment.
- **vs RAPO++**: RAPO++ distills feedback trajectories into a rewriter; Memoria preserves explicit, inspectable conditions, rewrite directions, and support counts. That audit trail does not establish which individual words caused an improvement.

## Rating

- Novelty: 4/5. The key contribution is tying cross-sample memory to diagnosed failures and paired repair outcomes.
- Experimental Thoroughness: 4/5. Both modalities, ablations, a second backbone, and human evaluation are included, but direct rule transfer between backbones is not established.
- Writing Quality: 4/5. Exploration and deployment are clearly separated; category counts in the appendices need clarification.
- Value: 4/5. The method offers a reusable repair policy for frozen video generators that repeatedly make similar temporal errors.

---
title: >-
  [Paper Note] IChart2Code: Benchmarking Multimodal Large Language Models for Interactive Chart Code Generation
description: >-
  [AAAI 2027][Multimodal VLM][Interactive Charts] IChart2Code evaluates 377 browser-based chart tasks, and TRAIL improves interaction correctness by 4.47 percentage points on average over direct prompting.
tags:
  - AAAI 2027
  - Multimodal VLM
  - Interactive Charts
  - Code Generation
  - Browser-Based Evaluation
date: 2026-12-10
content_hash: 471e79961f48995e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/code_intelligence/ichart2code_benchmarking_multimodal_large_language_models_for_interactive_chart_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/code_intelligence/ichart2code_benchmarking_multimodal_large_language_models_for_interactive_chart_/) for clean math rendering, diagrams, and cross-venue search.

# IChart2Code: Benchmarking Multimodal Large Language Models for Interactive Chart Code Generation

**Conference**: AAAI 2027 (author-reported; not independently verified)  
**arXiv**: [2609.32413](https://arxiv.org/abs/2609.32413)  
**Area**: Code Intelligence  
**Keywords**: interactive charts, code generation, browser-based evaluation, interaction trajectories, code revision  
**Web**: [https://en.papernotes.org/AAAI2027/code_intelligence/ichart2code_benchmarking_multimodal_large_language_models_for_interactive_chart_/](https://en.papernotes.org/AAAI2027/code_intelligence/ichart2code_benchmarking_multimodal_large_language_models_for_interactive_chart_/)  

## TL;DR

IChart2Code uses browser evidence to evaluate initial appearance, data, and interaction behavior on 377 chart tasks; its companion method, TRAIL, localizes failures from runtime trajectories and revises the code, improving interaction correctness by an average of 4.47 percentage points over direct prompting across four models.

## Background & Motivation

Reproducing an interactive chart takes more than drawing a convincing picture. In Figure 1, the generated heatmap looks right initially, but hovering over the same cell yields a tooltip that cannot display the correct category names. The problem is not that an image-similarity metric lacks sensitivity: the initial screenshot simply does not contain a state the user has yet to trigger. Plot2Code and ChartMimic primarily test chart reconstruction from visual references. Even with accompanying data files, as in Chart2Code, the initial rendering cannot show whether the event handler reads the right data.

Web generation benchmarks already use runtime tests to assess functionality. Interactive charts make it possible to specify more precisely what a test should observe. An action must reach a target with a data meaning, such as a particular cell or legend entry. A visible change is insufficient: the evaluator must check what changed and what should have stayed the same. This distinguishes an action that never fired, one that read the wrong field, and one that achieved the intended effect but altered unrelated state.

**Core Idea: Express each interaction requirement as a browser-verifiable state change, then use runtime evidence of the same kind to guide code revision rather than treating the initial screenshot or model self-critique as proof of correct behavior.**

## Method

### Overall Architecture

IChart2Code uses Task and Reference Construction to prepare inputs and reference evidence, then independently evaluates the final artifact with Itemized Browser Scoring. The model receives a reference screenshot, an interaction specification, and task-local data, and returns a single HTML file with embedded JavaScript and CSS. TRAIL is an inference-time alternative to direct prompting: the Developer drafts the HTML, the Inspector performs Inspection Planning and Trajectory-Based Localization, and the Developer carries out Evidence-Guided Revision. The diagram shows only TRAIL at inference time. The revised HTML is scored independently, with neither the scoring rubric nor judge outputs fed back into revision.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Public task input"] --> B["Developer draft"]
    A --> C["Inspection Planning"]
    B --> D["Trajectory-Based<br/>Localization"]
    C --> D
    D -->|Structured repair feedback| E["Evidence-Guided<br/>Revision"]
    B -->|Original HTML| E
    E --> F["HTML for independent scoring"]
```

### Key Designs

**1. Task and Reference Construction: Validate the reference implementation before releasing the task to models**

The authors start with public charts whose interactions can be observed and whose data can be recovered. They normalize these charts into structured seeds, derive variants, and remove near-duplicates. A model drafts a single-file implementation for each variant, and human annotators run it in a browser to correct the data, appearance, and action responses. The task is retained only if its reference implementation passes every executability test and rubric item. Models receive the reference screenshot, natural-language interaction specification, and task-local data, not the reference implementation. The benchmark can thus accept multiple valid implementations without judging them against requirements that no working reference has met.

Three annotators build binary rubric items for each task. Data and static visual items specify what to check and what condition must hold; interaction items additionally specify the trigger, target, effect, and expected outcome. The 377 tasks span 20 chart forms, 13 data families, and 6 interaction families, with 1,209 interaction requirements. Of those tasks, 334 cover more than one interaction family. Requirements do not map one-to-one onto rubric items: a tooltip requirement can entail separate checks for content and unintended changes to other state. There are 10,728 items across the data, static visual, and interaction dimensions, plus 1,508 executability tests.

**2. Itemized Browser Scoring: Gate on runtime viability, then score observable evidence**

The evaluator uses a sandboxed browser to check offline loading, absence of critical runtime errors, visible rendering, and nonblank content. Only candidates that pass all four tests proceed. Playwright captures the initial rendering and browser state. An interaction resolver maps a rubric item's trigger and target to browser actions, after which the evaluator collects the action trace, subsequent rendering, runtime state, and observed state changes. Data Fidelity checks the task-local data, Static Visual Correctness compares against the reference screenshot, and Interaction Correctness checks whether the action reached the intended target and produced the expected effect without altering chart properties that should remain unchanged.

The judge uses the task input and browser evidence to assign binary labels to applicable items. Let $R_x^m$ denote the applicable items for task $x$ in dimension $m$, $y_i$ the pass indicator for an item, and $e(S)$ whether candidate $S$ passes the executability gate. The task score is:

$$
\operatorname{Score}_m(x,S)=e(S)\frac{1}{|R_x^m|}\sum_{r_i\in R_x^m}y_i.
$$

A gate failure thus sets all three scores to zero; scores in the main results table are not averages conditioned on successful execution. OCR F1, OCR edit similarity, and structural similarity (SSIM) on the initial rendering are auxiliary diagnostics and do not replace itemized interaction scoring. Qwen3.6-Flash serves as the judge in the experiments but does not determine executability.

**3. Inspection Planning: Derive checks independently from public task inputs**

Giving the model the evaluation rubric during revision would obscure whether it can infer what the user wants. TRAIL's Inspector derives static and interaction checks from public task inputs alone, without seeing the reference implementation, judge outputs, or private construction metadata. A static check pairs an observable feature of the initial view with an expected condition; an interaction check specifies the trigger, semantic target, effect, and expected outcome. The checks establish the intended behavior before the candidate's actual behavior is examined, rather than rewriting the requirements to match the code.

**4. Trajectory-Based Localization: Connect visible symptoms to implementation context**

For static checks, the inspection environment collects evidence from the initial rendering and relevant task context. For interaction checks, it executes the actions in the browser and collects the initial state, executed actions, and observable states after those actions, indexed by check. A tooltip appearing after a hover establishes that the event elicited a response, but if the value or field name is wrong, the trajectory helps identify which expectation was violated. Code alone does not establish whether the bug surfaces, and the observed result alone may not reveal its cause. The Inspector therefore also sees a bounded HTML excerpt and compact summaries of document structure, data access, and interaction handlers.

**5. Evidence-Guided Revision: Tie each diagnosis and repair instruction to a failed check**

The Inspector links each diagnosis to its check and suggests a targeted repair. The Developer receives the original task, original HTML, and structured feedback and returns revised code. Instead of saying only that an interaction is wrong, the feedback can identify the trigger, target, and expectation that failed to line up. This happens at inference time, not through an additional training objective; the experiments allow at most one evidence-guided revision round. Independent evaluation still uses the reference rubric, not the Inspector's own checks.

## Key Experimental Results

### Main Results

Table 3 compares Direct, chain-of-thought (CoT), chart-adapted structured chain-of-thought (SCoT*), chart-adapted Self-Refine*, and TRAIL on the same 377 tasks. The following excerpt shows the four primary metrics (%, Direct → TRAIL in each cell). Self-Refine* also allows at most one revision, but matching the round limit does not imply matching model calls or runtime costs.

| Model | Executability | Data Fidelity | Static Visual Correctness | Interaction Correctness |
|---|---:|---:|---:|---:|
| Gemini 3.1 Flash-Lite | 96.02 → 96.82 | 76.60 → 77.38 | 59.42 → 61.85 | 78.38 → 77.88 |
| GPT-5.4 mini | 84.62 → 98.94 | 67.21 → 77.06 | 58.08 → 66.45 | 63.10 → 74.91 |
| Qwen3-VL-Plus | 84.62 → 89.39 | 60.84 → 63.92 | 47.63 → 47.68 | 60.91 → 62.42 |
| Qwen3-VL-8B-Instruct | 58.36 → 70.03 | 35.43 → 41.65 | 24.71 → 27.66 | 31.29 → 36.35 |

TRAIL improves the four primary metrics over Direct by an average of 7.89, 4.98, 3.45, and 4.47 percentage points, respectively. It ranks first in 14 of the 16 primary comparisons among the five complete methods. The exceptions are Gemini 3.1 Flash-Lite on Interaction Correctness (78.38% with Direct) and Qwen3-VL-Plus on Static Visual Correctness (48.25% with SCoT*). TRAIL leads all 12 automatic-metric comparisons and outscores Self-Refine* on all 28 model–metric pairs under the same maximum number of revision rounds.

### Ablation Study

Table 3 reports ablations only for Qwen3-VL-8B-Instruct. Scores are percentages. Removing execution diagnostics retains browser-executed trajectories; it does not mean running without a browser.

| Config | Executability | Data Fidelity | Static Visual Correctness | Interaction Correctness |
|---|---:|---:|---:|---:|
| Full TRAIL | 70.03 | 41.65 | 27.66 | 36.35 |
| Without execution diagnostics | 58.36 | 37.34 | 26.29 | 32.07 |
| Without implementation context | 55.97 | 36.49 | 21.74 | 30.27 |
| With unstructured feedback | 49.60 | 30.66 | 22.15 | 26.54 |

Removing execution diagnostics returns Executability to the Direct level of 58.36%. Removing implementation context lowers static visual and interaction scores by 5.92 and 6.08 percentage points, respectively. Unstructured feedback produces the worst result among the three ablation variants on five of the seven metrics, including the automatic metrics in the count. The comparisons support complementary roles for these components on this model, but do not establish the same ranking for other models.

### Key Findings

- Judge validation samples 100 Direct tasks and uses 200 outputs from Gemini 3.1 Flash-Lite and Qwen3-VL-8B-Instruct, yielding 5,790 item-level judgments. Three human annotators label the items independently before adjudication. With pass as the positive class, the judge's micro-averaged F1 is 0.8844; the static visual, interaction, and data scores are 0.9317, 0.8665, and 0.8403, respectively (Table 4).
- With the judge model, task inputs, and observations held fixed, itemized rubric scoring is closer to human judgment than holistic scoring without the rubric. For Interaction Correctness, task-level Pearson correlation rises from 0.7407 to 0.9220 and mean absolute error falls from 19.80 to 9.20 points (Table 5). This measures evaluation validity, not gains in generation quality.
- Of 1,508 Direct outputs, 19.1% fail the executability gate. Among the 1,220 outputs that pass, 25.8%, 41.3%, and 27.8% fail at least one data, static visual, and interaction item, respectively (Figure 3). The leading issues are missing or extraneous data, text or annotation mismatches, and incorrect interaction content or feedback. These any-item failure rates are not the complements of the main table's scores.

## Highlights & Insights

- The benchmark extends chart reproduction from matching the initial look to behaving correctly after an action. Separating triggers, targets, effects, and expected outcomes distinguishes missing effects from effects on the wrong element and effects that are themselves incorrect.
- TRAIL separates the specification from implementation diagnosis. The public input is sufficient to derive an inspection plan; trajectories and limited code context are only combined afterward to locate causes. The same separation can help test dashboards where a legend toggle or filter affects several views.

## Limitations & Future Work

- The current scope is chiefly reproduction of single-file interactive charts. The authors propose instruction-guided editing, multi-step chart reasoning, and compositional interaction workflows. Current scores do not establish generalization to these settings.
- Judge validation covers Direct outputs from only two models, and data fidelity judgments in particular should not be treated as human ground truth. The local cache contains the main methods and results but no separate appendix; finer prompt and runtime settings were not independently checked.
- The aggregate metrics tie executability to downstream quality. Reporting scores conditional on passing the gate would help separate them, alongside measurements of model calls, browser operation costs, and the benefits of additional revision rounds.

## Related Work & Insights

- **vs ChartMimic and Chart2Code**: Both provide context for static chart reconstruction, and Chart2Code can also provide task-local data. IChart2Code adds behavioral constraints after browser actions rather than treating screenshot similarity as interaction correctness.
- **vs Dashboard2Code and Interaction2Code**: These works also evaluate dynamic web artifacts. IChart2Code narrows the scope to charts, allowing it to use task-local data to verify the target element and its state changes rather than merely checking whether the page reacts.

## Rating

- Novelty: 4/5. Connects chart behavior evaluation and trajectory-guided revision in the same task.
- Experimental Thoroughness: 4/5. Includes multiple models, ablations, and human comparison, but lacks a comparison with equal model-call costs.
- Writing Quality: 4/5. Clearly separates the task, judge, and revision process, and distinguishes what browser evidence and code context establish.
- Value: 4/5. Measures interactive chart code quality and offers an evaluation design for similar executable artifacts.

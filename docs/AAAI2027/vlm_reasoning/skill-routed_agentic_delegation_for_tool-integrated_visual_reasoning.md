---
title: >-
  [Paper Note] Skill-Routed Agentic Delegation for Tool-Integrated Visual Reasoning
description: >-
  [AAAI 2027][Vision-Language Reasoning][Skill Routing] SAGE delegates local visual evidence gathering to isolated subagents and sends only the evidence needed for final question answering back to the orchestrator.
tags:
  - AAAI 2027
  - Vision-Language Reasoning
  - Skill Routing
  - Visual Question Answering
  - Context Isolation
content_hash: af56ec2e558e42ea
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/vlm_reasoning/skill-routed_agentic_delegation_for_tool-integrated_visual_reasoning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/vlm_reasoning/skill-routed_agentic_delegation_for_tool-integrated_visual_reasoning/) for clean math rendering, diagrams, and cross-venue search.

# Skill-Routed Agentic Delegation for Tool-Integrated Visual Reasoning

**Conference**: AAAI 2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.11154](https://arxiv.org/abs/2612.11154)  
**Area**: VLM Reasoning  
**Keywords**: tool-integrated visual reasoning, skill routing, agentic delegation, context isolation, visual evidence  
**Web**: [https://en.papernotes.org/AAAI2027/vlm_reasoning/skill-routed_agentic_delegation_for_tool-integrated_visual_reasoning/](https://en.papernotes.org/AAAI2027/vlm_reasoning/skill-routed_agentic_delegation_for_tool-integrated_visual_reasoning/)  

## TL;DR

SAGE separates global planning from local visual evidence gathering, routes visual skills to subagents as needed, and synthesizes only the necessary evidence; it achieves leading or competitive results across ten evaluation settings, but context isolation does not reduce total system cost by itself.

## Background & Motivation

Small text, fine-grained attributes, and relative positions in high-resolution images can be hard to infer from the whole image. Tool-integrated visual reasoning lets a vision-language model (VLM) alternate between inspecting an image, cropping or enlarging it, and examining the new view. PyVision and Visual Sketchpad show the value of this approach. In a single-agent ReAct loop, however, useful views share a context with failed crops, stale coordinates, and repeated self-corrections. Even after seeing the correct clue, the model can lose track of it and lean on irrelevant details from subsequent attempts.

Global reasoning needs the original question, the observations already established, and a sense of what remains unknown. The details of how to read one word in a large image matter only during local execution. Taking those details out of the main context can reduce interference, but a subagent given only “find this word” still has to work out when to crop, how to check that it read the correct object, and when to stop. **Core Idea**: delegate the evidence request together with a suitable visual skill, keep the execution trace in the subagent's window, and return only evidence the orchestrator can review.

## Method

### Overall Architecture

The input is an image and a question; the output is a final answer to that question. Global Orchestration and Skill Routing decides whether to answer directly or issue one local evidence request. Isolated Execution and Evidence Handoff handles image operations and sends back an observation so the orchestrator can decide whether more evidence is needed. Offline Visual Skill Construction provides the skill library and routing guide, while Orchestrator Supervised Fine-Tuning teaches when to delegate, how to assign a subtask, and how to review evidence. Neither offline step runs on each test question.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    Q["Image and question"] --> O["Global Orchestration<br/>and Skill Routing"]
    O -->|Delegate evidence gathering| S["Isolated Execution<br/>and Evidence Handoff"]
    S -->|Compact report| O
    O -->|Commit answer| A["Final answer"]
    K["Visual Skill Construction"] -.->|Offline: library and routing guide| O
    F["Orchestrator Supervised<br/>Fine-Tuning"] -.->|Offline: update orchestrator| O
```

### Key Designs

**1. Global Orchestration and Skill Routing: delegate what is missing**

On each turn, the orchestrator can commit a final answer or delegate once; it does not perform image processing itself. Rather than handing off the whole question, it specifies the next observation needed and packages an instruction, minimal relevant context, a tool, and a skill (Instruction–Context–Tool–Skill, ICTS). The routing guide describes what kind of evidence each skill can help collect: reading a sign and judging its position relative to something else call for different operations. The orchestrator can skip delegation if the whole image supports a reliable answer, or delegate without a skill if none applies.

A returned observation is not ground truth. The orchestrator checks that it refers to the right object, covers the requested attribute, and supports an answer to the original question. Not finding an object does not establish that it is absent. If the evidence is incomplete, the orchestrator can ask for a more targeted check; if the budget runs out, it answers from the evidence on hand and the original image.

**2. Isolated Execution and Evidence Handoff: keep local trial and error out of the main context**

The subagent uses image tools to gather local evidence in an isolated context and returns a compact report rather than its full execution trace. It sees only what is in its delegation package and alternates reasoning, action, and observation in a bounded ReAct loop. The report indicates whether the target was found, not found, or uncertain, alongside a short observation and its basis. The system can retain at most one final evidence image per delegation in a registry for later subtasks to reference.

Irrelevant crops and incorrect coordinates therefore do not automatically carry over into the next global planning turn, but key observations remain usable. This interface also loses information: a crop of a chart might not show the bar, category label, and axis together. If the report leaves out how those elements line up, the orchestrator may miss an apparently consistent but incorrect reading.

**3. Visual Skill Construction: distill evidence-gathering procedures from interaction traces**

The authors collect trajectories with a tool-augmented Qwen3.5-397B-A17B and use an unnamed proprietary model to identify recurring evidence needs. A skill is not a single crop function but a versioned procedure: it specifies when to use it, how to organize image operations, how to verify and stop, and when to attempt bounded recovery. Reusable image-processing components undergo interface and artifact checks. The routing guide summarizes each skill's applicability, and only the selected skill goes into the subagent prompt.

Frozen Qwen3.5-9B then runs 4 rollouts on each of 8 training items, producing 32 trajectories per update. Qwen3.5-397B-A17B compares successes and failures to revise the skills and the routing guide. Changes must pass artifact checks and a full development-set evaluation. Revisions must not lower the development score; adding a skill requires an additional improvement margin, and at most one new skill can be proposed per update. After 2 updates, the frozen library contains 10 skills and 13 validated visual-processing components. This gate protects aggregate development performance, not performance on every test slice.

**4. Orchestrator Supervised Fine-Tuning: select good delegations from correct trajectories**

A correct answer does not guarantee that the subtask was concise, the skill was appropriate, or the evidence justified the conclusion. A teacher orchestrator and a frozen 9B subagent generate full trajectories, which are filtered for answer correctness and interaction rules. A multimodal judge then assesses reasoning, delegation instructions, skill selection, evidence synthesis, and efficiency. The retained demonstrations are serialized into a single-action-per-turn protocol for supervised fine-tuning (SFT). Training updates how the orchestrator decides and reviews; the subagent's weights stay frozen, and its behavior changes at inference time according to the skill it receives.

### A Worked Example

In the HR-Bench 8K example in Appendix D.4, the question asks about the colors of a distant sign, with a pair of colors in each option. The first delegation finds the sign beside a wall but reports only its white background, which does not match any complete option. The orchestrator does not treat “found” as “answered.” It asks for a second inspection of the same sign, this time requesting all visible colors. The second report confirms yellow lettering on the white background, allowing the orchestrator to choose yellow and white. The status describes the outcome of a local task; answering the original question still requires checking whether the evidence covers all requested attributes.

### Loss & Training

Appendix A.1 reports that 17,424 of 28,591 raw trajectories had correct answers. Rule-based filtering left 9,803, of which 9,460 were successfully scored by the multimodal judge. Requiring a mean score of at least 3.5 and no dimension at 1 or below left 8,121 trajectories for SFT. The authors state that the evaluation splits were not used at these stages.

The Qwen3.5-4B and Qwen3.5-9B orchestrators are fine-tuned with LoRA at rank 64 and $\alpha=128$, for 3 epochs with an effective batch size of 32 and a learning rate of $10^{-4}$. At inference time, the orchestrator has at most 5 turns and can delegate at most 5 subtasks per question. Each subtask has a budget of 15 steps and a 64K-token context limit. The orchestrator reviews evidence during inference; this is separate from the answer verifier used in offline evaluation.

## Key Experimental Results

### Main Results

Selected results from Tables 1–2 are shown below as accuracy (%). O9B-S27B denotes a 9B orchestrator with a 27B subagent. SAGE's AVG@8 is the arithmetic mean of accuracy over 8 independent runs, not the probability of succeeding on any of 8 attempts. A fixed Qwen3.5-27B verifier checks answer equivalence from the question and answer text without seeing the image. External comparisons should not be assumed to share the same sampling budget.

| Dataset | SAGE O9B-S9B | SAGE O9B-S27B | Representative comparison from the source table |
|---|---:|---:|---|
| V* Bench | 93.7 | 95.6 | Vision-OPD-9B / TTSP-8B: 94.8 |
| HR-Bench 8K | 85.0 | 88.2 | Gemini 3.1 Pro: 86.9 |
| VisualProbe Hard | 48.5 | 60.1 | PixelEyes: 59.4 |
| MVToolBench | 53.5 | 58.3 | CodeVision-8B: 62.7 |
| ChartQAPro | 60.7 | 63.3 | Gemini 2.5 Pro: 66.8 |
| TIR-Bench | 35.3 | 39.9 | o4-mini-TU: 37.5 |

### Ablation Study

Table 3 compares four configurations. A1/A2 are single-agent systems without/with skills; B1/B2 use context-isolated delegation without/with routed skills. The delegated configurations use a 9B orchestrator and a 9B subagent. This is a separate architecture ablation; B2 should not be read as the row for the same-sized SFT model in the main results.

| Dataset | A1 | A2 | B1 | B2 |
|---|---:|---:|---:|---:|
| V* Bench | 86.9 | 89.3 | 90.3 | 91.8 |
| HR-Bench 4K | 84.8 | 84.8 | 86.3 | 86.8 |
| HR-Bench 8K | 78.1 | 80.2 | 79.1 | 83.7 |
| MVToolBench | 36.0 | 45.3 | 45.4 | 48.5 |
| Macro average | 71.5 | 74.9 | 75.3 | 77.7 |

### Key Findings

- B2, which combines isolated delegation with routed skills, leads on all four settings in Table 3. Macro-average accuracy rises from 71.5% for A1 to 77.7%. The individual effects vary by task: skills alone leave HR-Bench 4K unchanged, whereas A2 outperforms B1 on HR-Bench 8K.
- Across the eight settings pooled in Table 5, code executions per run fall from 3.5 to 3.4 between B1 and B2 while the complete-report rate rises from 50.2% to 83.6%. Appendix A.6 reports that total tokens rise from 29,873 to 34,595. Slightly fewer tool calls do not imply less total compute.
- With a fixed 9B subagent in Table 4, the fine-tuned 4B orchestrator has a macro average of 71.0%, close to 70.8% for the 27B orchestrator without SFT. In the main tables, switching the subagent from 9B to 27B improves all ten settings for both orchestrator sizes, but SAGE does not beat every external comparator on every setting.

## Highlights & Insights

- The delegation interface hands off both what to do and how to gather evidence, without outsourcing the final answer. The orchestrator retains the question and its answer constraints while the subagent focuses on a verifiable observation.
- A small orchestrator does not imply that the subagent should also be as small as possible. Tables 1–2 and 4 suggest comparing investment in local evidence gathering against investment in orchestrator capacity before scaling both together.
- Inspect skill versions by task. In Figure 4, HR-Bench 8K drops from 81.3% in v1 to 79.3% in v2 before recovering to 83.7% in v3. Passing aggregate development checks does not guarantee that intermediate versions improve across the board.

## Limitations & Future Work

- The authors report weaker performance on complex program synthesis and holistic reasoning. In the dense-chart example in Appendix D.6, two local subtasks agree on the wrong bar indices. Repeated agreement cannot fix a shared visual alignment error. One follow-up would be to require evidence that shows bars, axis labels, and their correspondence together, then test whether shared errors fall.
- Context isolation reduces interference from local traces, not total token cost. A fair comparison still needs matched latency, budget, and hardware. Report completeness and visual evidence correctness should also be measured separately.
- Appendix A.4 reports 98.6% agreement between two binary verifiers on 1,030 samples. This is a spot check of answer-text scoring, not a human review or a validation of intermediate visual evidence.

## Related Work & Insights

- **vs PyVision**: PyVision shows how dynamic tool use helps a model inspect fine details. SAGE retains a local tool loop and changes which observations enter the global planning context.
- **vs XSkill**: Both reuse experience from visual interactions. SAGE attaches a skill to a particular delegation, runs it in a transient subagent, and has the orchestrator review the evidence it returns.
- **vs AORCHESTRA**: Both instantiate subagents on demand. SAGE additionally routes a visual evidence-gathering procedure so the subagent need not devise one from the task description alone.

## Rating

- Novelty: 4/5. Skill routing and context isolation share one delegation interface, although both ideas have precedents individually.
- Experimental Thoroughness: 4/5. Main results, architecture ablations, and behavioral diagnostics are provided, but there is no matched end-to-end cost comparison.
- Writing Quality: 4/5. The main text and appendix make the control loop traceable; the same-sized configurations in the main results and architecture ablation need to be kept distinct.
- Value: 4/5. The high-resolution visual question answering examples show where to split a task and what evidence is worth returning.

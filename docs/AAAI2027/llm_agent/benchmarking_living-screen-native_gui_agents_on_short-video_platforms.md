---
title: >-
  [Paper Note] Benchmarking Living-Screen-Native GUI Agents on Short-Video Platforms
description: >-
  [AAAI 2027][LLM Agent][Active observation] LivingScreen measures how GUI agents allocate viewing time and complete tasks on a continuously playing short-video interface.
tags:
  - AAAI 2027
  - LLM Agent
  - GUI agents
  - Active observation
  - Short video
content_hash: f1b4b073b0243ce2
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_agent/benchmarking_living-screen-native_gui_agents_on_short-video_platforms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_agent/benchmarking_living-screen-native_gui_agents_on_short-video_platforms/) for clean math rendering, diagrams, and cross-venue search.

# Benchmarking Living-Screen-Native GUI Agents on Short-Video Platforms

**Conference**: AAAI 2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2606.04701](https://arxiv.org/abs/2606.04701)  
**Code**: [https://github.com/BITHLP/LivingScreen](https://github.com/BITHLP/LivingScreen)  
**Area**: LLM Agent  
**Keywords**: GUI agents, short video, active observation, information efficiency  
**Web**: [https://en.papernotes.org/AAAI2027/llm_agent/benchmarking_living-screen-native_gui_agents_on_short-video_platforms/](https://en.papernotes.org/AAAI2027/llm_agent/benchmarking_living-screen-native_gui_agents_on_short-video_platforms/)  

## TL;DR

LivingScreen measures how agents allocate observations and complete tasks in a continuously playing short-video replica: the best model averages 69.3% success versus 94.0% for one human participant, while recording a larger fraction of the feed.

## Background & Motivation

Video QA benchmarks such as Video-MME give a model the footage and the question, testing how well it understands supplied material. GUI agent benchmarks instead require models to locate controls and operate them, but typically treat the screen as a snapshot updated after each action. Short-video interfaces break both assumptions: the playhead moves while the model considers its next step, and titles, comments, and footage share a screen, so seeing one clue does not mean the other evidence has been examined.

A browser replica lets the benchmark fix feeds and grading criteria while retaining autoplay, interaction, and limited visibility. Rather than providing every clip as free context, LivingScreen lets the agent decide whether to take a frame or record a clip, how long and how densely to sample, and whether to let playback advance without recording. **Core idea**: treat information gathering as a GUI decision with a cost, and evaluate it alongside the final answer or task state.

## Method

### Overall Architecture

LivingScreen first uses the **Dynamic Screen** to define how state changes with time and actions, then supplies a user goal and controlled content through **Tasks and Feeds**. The **Observation–Action Loop** uses the latest screen feedback to select an interaction or gather more evidence, receiving updated feedback for the next turn. **Success and Cost Scoring** checks the answer option or terminal state and measures tool use and observation cost across the trajectory. The diagram shows benchmark construction and inference-time evaluation, not model training.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Dynamic Screen"] --> B["Tasks and Feeds"]
    B --> C["Observation–Action Loop"]
    C -->|New screen feedback| C
    C -->|Episode ends| D["Success and Cost Scoring"]
    D --> E["Accuracy and cost"]
```

### Key Designs

**1. Dynamic Screen: playback continues during inference**

A short-video interface has two kinds of state change: playback and automatic loading happen over time, while a swipe or seek changes the starting point for subsequent evolution. The paper replaces the usual stepwise transition of a partially observable Markov decision process (POMDP) with autonomous evolution and discrete action-induced jumps. Identical clicks at different playback times may therefore yield different evidence, and the previous screenshot may no longer correspond to the current screen.

LivingScreen implements this setting in a self-hosted browser interface that renders the player, progress bar, comments, and author information together. Agents receive visual feedback only through rendered screenshots or screen recordings, without access to the DOM, accessibility tree, or raw video files. This restriction separates knowing which clue to seek from actually obtaining it through the interface.

**2. Tasks and Feeds: finding the right material and deciding when it is enough**

The authors cluster videos by keyword, select a topical cluster, mix in randomly sampled off-topic videos, and shuffle the feed. Annotators can reorder or remove items and replace distractors before writing a question and its correct option or target terminal state. A pilot batch calibrates judgments before large-scale annotation. DeepSeek-V4 then screens for shortcuts using titles, tags, and author bios alone; 74.3% of authored tasks survive this stage. Another annotator attempts each surviving task and reviews ambiguities. This procedure tests against one text-only baseline; it does not prove that no other shortcuts exist.

The final benchmark has 499 tasks and 1,528 unique videos, with 5.62 videos per feed on average. L1 tests atomic operations such as saving a specified video. L2 tests cross-source understanding, such as using footage and comments to distinguish similar candidates, and includes unanswerable items. L3 turns a judgment into a GUI action, such as saving content that matches a stated preference. An agent can operate reliably in L1 yet select the wrong target in L3; it can also understand the content but fail at execution.

**3. Observation–Action Loop: letting the agent choose how long to watch**

Given the user goal and the latest screen feedback, the agent issues its next tool call instead of answering after consuming a supplied video. Ordinary actions such as clicking or swiping return a single screenshot. Waiting advances playback and returns a screenshot afterward without capturing the intervening segment. Active recording captures the rendered screen at the selected duration and frame rate, returning either a continuous clip with interface context or a time-ordered image sequence, depending on the backbone's input modality. Letting time pass and acquiring visual evidence from that interval are thus different actions.

The comparison uses a common single-agent wrapper with explicit reasoning before each tool call. The default allows up to 30 steps per episode and retains the rest of the interaction history but only the most recent screenshot or recording in visual context. When evidence spans videos, the model cannot count on earlier frames remaining in its input. This configuration is a shared experimental reference, not a new training algorithm.

**4. Success and Cost Scoring: recording time does not measure useful evidence**

Task success rate (SR) checks the selected option in L2 and requires an exact match to the target terminal state in L1 and L3. Number of steps (NS) is the mean number of tool calls per episode. Watch ratio (WR) is computed per episode and then averaged. The episode-level definition is:

$$
\mathrm{WR}_{\mathrm{episode}} = \frac{\sum_j d_j}{T_{\mathrm{feed}}}.
$$

Here $d_j$ is the duration requested by the $j$th active recording call and $T_{\mathrm{feed}}$ is the total runtime of all videos in the current feed. Repeated viewing counts again; screenshots, waiting, and model inference time are excluded, and frame rate does not change WR. A low WR may reflect effective filtering or missed evidence. Denser sampling can also increase the frame count without changing WR, so Appendix E.1 reports frames separately. SR, NS, and WR should be read together; WR is not end-to-end latency.

## Key Experimental Results

### Main Results

Selected rows from Table 2. SR and WR are percentages, and the L1–L3 columns show per-tier SR. The human baseline is one PhD participant who did not annotate the dataset and used a separate interface for screenshots and sampled observations. The paper does not report human NS because these interactions do not map directly to model tool calls.

| Baseline | Mean SR (%) | Mean NS | Mean WR (%) | L1 (%) | L2 (%) | L3 (%) |
|---|---:|---:|---:|---:|---:|---:|
| Human | 94.0 | — | 9.7 | 100.0 | 88.0 | 94.1 |
| Gemini-3.5-Flash | 69.3 | 8.0 | 11.9 | 90.4 | 60.2 | 57.4 |
| Gemini-3.1-Pro | 66.2 | 7.6 | 11.6 | 87.7 | 64.2 | 46.8 |
| Doubao-Seed-2.0-Pro | 64.8 | 8.1 | 15.5 | 88.6 | 68.3 | 37.6 |
| Doubao-Seed-1.8 | 65.6 | 9.5 | 25.1 | 86.8 | 64.4 | 45.5 |
| Claude-Opus-4.6 | 45.6 | 9.7 | 8.5 | 64.0 | 45.1 | 27.7 |

Gemini-3.5-Flash scores 24.7 percentage points below the single human participant on mean SR despite a WR that is 2.2 points higher. Doubao-Seed-2.0-Pro outperforms Gemini-3.5-Flash in L2 but scores lower in L3, illustrating that answering a question and translating a judgment into the required terminal state are different abilities.

### Ablation Study

Table 8 in Appendix E.4 removes active recording for the same model while keeping waiting and screenshots. Table 3 tests wrapper configurations with Doubao-Seed-1.8: removing explicit reasoning reduces SR from 65.6% to 58.8%. Both the 20-step and 40-step configurations retain five visual observations, so comparing either with the default, which retains one, does not isolate the effect of the step budget.

| Doubao-Seed-2.0-Pro Configuration | L1 SR (%) | L2 SR (%) | L3 SR (%) |
|---|---:|---:|---:|
| Default | 88.6 | 68.3 | 37.6 |
| Without active recording | 88.6 | 19.6 | 15.9 |

The same appendix reports that pausing playback during inference raises mean SR from 64.8% to 75.0% for Doubao-Seed-2.0-Pro. This measures a change in timing conditions, not an improvement to the model under the original live setting.

Table 5 changes only the observation prompt for Doubao-Seed-1.8. SR and WR are from the full benchmark; under- and over-observation are from the labeled L2/L3 subset.

| Prompt | SR (%) | WR (%) | Under-observation (%) | Over-observation (%) |
|---|---:|---:|---:|---:|
| Default | 65.6 | 25.1 | 48 | 43 |
| Watch-Less | 56.3 | 19.3 | 59 | 32 |
| Watch-More | 57.1 | 32.2 | 40 | 69 |
| Mimic-Human | 59.4 | 23.6 | 50 | 36 |

### Key Findings

- The authors sampled 100 trajectories for each of four models, split equally between L2 and L3. Annotators marked insufficient viewing of necessary evidence as under-observation and substantial viewing of irrelevant or already understood content as over-observation. At the trajectory level, the rates were 39%–61% and 25%–43%, respectively, and both occurred in 9%–24% of trajectories (Table 4).
- For the human participant, 52.0% of per-video observations were brief glances (recording more than 0% and no more than 10% of the video); none of the four focal models exceeded 26% (Figure 3). The distribution suggests the human screened more often with small samples, but a single participant cannot establish a general strategy.
- None of the three prompts improved SR. An instruction to watch more or less shifts total recording volume but cannot replace decisions about the relevance and sufficiency of evidence for each item.

## Highlights & Insights

- Continuous playback makes observation timing part of the task. The paused control shows that conventional screenshot protocols can hide some real-time interaction difficulties, while the recording ablation shows that screenshots alone are insufficient for many cross-source tasks.
- Tracking missed and excessive viewing separately is more diagnostic than ranking by total recording time. A single episode can overspend on distractors and undersample the evidence needed to answer.
- Separating results by how tasks are graded avoids confusing proficient interface use with goal completion. Other controlled, automatically updating interfaces could similarly track operations, evidence acquisition, and terminal state separately.

## Limitations & Future Work

- The environment reproduces one Chinese short-video interface, without a live recommendation engine, account personalization, or social graph. Results do not directly extend to other languages, platforms, or production use.
- The human baseline uses one participant, and the prompt intervention tests one model. The current evidence cannot establish how stable the observation differences are across people or models.
- WR measures recorded duration, not latency, model input cost, or actual attention. Future evaluations could jointly report frame count, latency, and evidence coverage. The paper recommends human oversight before real-platform use.

## Related Work & Insights

- **vs Video-MME**: Video-MME supplies footage to test understanding. LivingScreen makes selection part of interaction, so its success rate cannot be interpreted as video recognition ability alone.
- **vs VisualWebArena**: Both require operating on visual interface cues; LivingScreen specifically evaluates autoplay and selectable observation windows.
- **vs VideoTree**: Both select task-relevant evidence, but VideoTree selects segments of an existing video, whereas LivingScreen observations also depend on playback state, visible interface content, and previous actions.

## Rating

- Novelty: 4/5. Modeling observation windows together with GUI actions defines a setting distinct from offline video QA.
- Experimental Thoroughness: 4/5. Model comparisons, trajectory labels, and timing ablations complement one another, although human and intervention coverage is limited.
- Writing Quality: 4/5. The task, terminal state, and cost are clearly separated; the cost tables should be read with the aggregation protocol in the appendix.
- Value: 4/5. The benchmark provides a more diagnostic reference for agents on dynamic interfaces than success rate alone.

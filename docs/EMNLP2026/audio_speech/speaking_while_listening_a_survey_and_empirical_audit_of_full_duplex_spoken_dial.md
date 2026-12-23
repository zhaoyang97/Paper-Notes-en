---
title: >-
  [Paper Note] Speaking While Listening: A Survey and Empirical Audit of Full-Duplex Spoken Dialogue Systems
description: >-
  [EMNLP 2026][Audio & Speech][Full-Duplex Spoken Dialogue Systems] This survey and empirical audit paper introduces three complementary frameworks—an L0–L3 Architectural Hierarchy, a T×I×R Interaction Ontology, and a 5-state Decision State Machine—to disambiguate the "full-duplex" dialogue landscape, coupled with independent evaluations under Full-Duplex-Bench v1.5 revealing a striking realization gap driven by training data coverage rather than architectural reach.
tags:
  - "EMNLP 2026"
  - "Audio & Speech"
  - "Full-Duplex Dialogue"
  - "Spoken Language Models"
  - "Turn-Taking"
  - "Empirical Audit"
  - "L0-L3 Hierarchy"
date: 2026-11-10
content_hash: 4c13f45c60a94fdf
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/audio_speech/speaking_while_listening_a_survey_and_empirical_audit_of_full_duplex_spoken_dial/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/audio_speech/speaking_while_listening_a_survey_and_empirical_audit_of_full_duplex_spoken_dial/) for clean math rendering, diagrams, and cross-venue search.

# Speaking While Listening: A Survey and Empirical Audit of Full-Duplex Spoken Dialogue Systems

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1126/)  
**Code**: [https://github.com/MM-Speech/DuplexSurvey](https://github.com/MM-Speech/DuplexSurvey)  
**Area**: Audio & Speech  
**Keywords**: Full-Duplex Spoken Dialogue Systems, Architectural Hierarchy, Interaction Ontology, Decision State Machine, Realization Gap  
**Web**: [https://en.papernotes.org/EMNLP2026/audio_speech/speaking_while_listening_a_survey_and_empirical_audit_of_full_duplex_spoken_dial/](https://en.papernotes.org/EMNLP2026/audio_speech/speaking_while_listening_a_survey_and_empirical_audit_of_full_duplex_spoken_dial/)  

## TL;DR
This survey and empirical audit introduces three complementary frameworks—an L0–L3 Architectural Hierarchy, a $T \times I \times R$ Interaction Ontology, and a 5-state Decision State Machine—to dismantle the ambiguity surrounding "full-duplex" spoken dialogue systems, proving through independent Full-Duplex-Bench v1.5 evaluations that observed performance is fundamentally constrained by training data cell coverage rather than architectural reach alone.

## Background & Motivation
Spoken dialogue systems have undergone a profound paradigm shift in the large language model (LLM) era. Prior to end-to-end multimodal foundation models, production-scale modular pipelines—most prominently demonstrated by Google Duplex in 2018, Ant Group in 2021, and Alibaba DAMO Academy in 2022—had already operationalized full-duplex conversational features such as barge-in and turn-taking via cascaded Voice Activity Detection (VAD), End-of-Turn (EoT) classifiers, and Dialogue Managers (DM). What radically disrupted the landscape was OpenAI's demonstration of GPT-4o in May 2024, which popularized real-time, smooth mid-utterance interruptions in a native speech-to-speech interaction. Consequently, full-duplex interaction ceased to be a niche telephonic engineering feature and escalated into a baseline consumer product expectation. In the following two years, more than a dozen systems emerged under the "full-duplex" banner, including Moshi, MinMo, OmniFlatten, SyncLLM, LSLM, and FireRedChat. However, these systems cluster under an identical marketing label despite functioning in radically incompatible ways—ranging from external rule-based heuristic controllers to hidden-state predictors and parallel multi-stream token decoders.

The core tension driving current confusion in the field is that this conceptual grouping obscures decisive differences in actual interaction coverage, physical latency profiles, and failure modes. Prior surveys typically collapse the entire design space onto a single crude axis, such as cascaded versus end-to-end, or engineered heuristics versus learned representations. Such one-dimensional taxonomies exhibit three critical blind spots: first, they fail to specify at which layer of the model stack a duplex decision is physically made (outside the LLM, at the continuous latent state, or directly within the autoregressive token sequence); second, they fail to articulate the rich taxonomy of fine-grained interaction types that a truly synchronous dialogue system must handle (such as distinguishing listener backchannels from competitive barge-ins); third, they cannot describe the moment-by-moment dynamic state transitions of a system across evolving acoustic turns. As a result, architectural capacity is routinely conflated with actual behavioral mastery.

This paper tackles these ambiguities by establishing an orthogonal, grounded, and builder-oriented conceptual and empirical framework. The authors bridge the gap between abstract architectural taxonomy and rigorous benchmark behavior by operationalizing three formal frameworks alongside extensive independent re-evaluations under the standardized Full-Duplex-Bench (FDB) v1.5 protocol across open-source and modular baselines. **Core idea: Introduce an orthogonal tri-framework comprising the L0–L3 Architectural Hierarchy, the T×I×R Interaction Ontology, and a 5-state Decision State Machine, empirically demonstrating through rigorous audit that the persistent realization gap between theoretical architectural capacity and actual full-duplex behavior is primarily bounded by the cell-coverage distribution of training data.**

## Method

### Overall Architecture
The paper proposes an end-to-end methodology to formally classify, audit, and benchmark full-duplex spoken dialogue systems. The theoretical foundation is structured around three mutually reinforcing pillars: (i) an **L0–L3 Architectural Hierarchy** that classifies systems strictly by where in the model stack the arbitration decision (Listen, Speak, Wait, Dual) is executed; (ii) a **$T \times I \times R$ Interaction Ontology** that formalizes interaction moments along three orthogonal axes: temporal coordination ($T$), user communicative intent ($I$), and system action policy ($R$); and (iii) a **Five-State Decision State Machine (FSM)** consisting of 5 states and 11 formal transitions that track continuous dynamic behavior.

On the empirical front, the framework couples this theoretical taxonomy to a dual-axis audit: an architectural reach audit (E1), an original literature claim audit (E2), and an independent empirical evaluation (E3) under Full-Duplex-Bench (FDB) v1.5 across 498 standardized scenarios. This design exposes the divergence between architectural capability and learned policy, specifically isolating why architectures capable of concurrent audio processing consistently fail on specific interaction cells.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Continuous Audio Streams<br/>User Inbound + System Playback"] --> B["L0–L3 Architectural Hierarchy<br/>Module / Hidden-state / Token / Representation"]
    B --> C["T×I×R Interaction Ontology<br/>Temporal T × Intent I × System Response R"]
    C --> D["Five-State Decision State Machine<br/>5 States / 11 Transitions / Disambiguated DUAL"]
    D --> E["Independent Empirical Audit<br/>FDB v1.5 Behavior + Strict Stop-Latency Screen"]
    E --> F["Diagnostic Bottleneck Analysis<br/>Realization Gap / Data Bottleneck / L3 Frontiers"]
```

### Key Designs

**1. L0–L3 Architectural Hierarchy: Locating where duplex decisions are made**
To replace coarse "cascaded vs. end-to-end" dichotomies, the paper establishes an L0–L3 hierarchy defining the exact depth in the stack where the duplex decision is executed. **L0 (Module-level)** systems delegate the duplex decision to an external scheduler outside the generative LLM (e.g., streaming VAD, semantic EoT classifier, rule-based dialogue managers), exemplified by FireRedChat, FlexDuo, X-Talk, and SoulX-Duplug. **L1 (Hidden-state-level)** systems feature an external predictor module that directly reads the LLM's intermediate continuous hidden states $h_t$ to trigger real-time turn-taking decisions, as seen in MinMo and Freeze-Omni (as well as the structural attractor shared by Qwen-Omni's Thinker–Talker streaming architecture). **L2 (Token-level)** systems completely dissolve the external controller by encoding the duplex decision directly within the autoregressive token sequence itself; representative designs span parallel multi-stream decoders (Moshi, Fun-Audio-Chat), flattened sequence token interleaving (OmniFlatten), chunk-alternated token blocks (SyncLLM), discrete state tokens (Covo-Audio's THINK/SHIFT/BREAK tokens), and continuous embedding token streams (SALMONN-omni). **L3 (Representation-level)** represents the open frontier where user and system audio causally update a joint, continuous shared latent representation $z_t$ without discrete tokenization or explicit interleaving boundaries. This hierarchy proves that L0 remains a competitive, active modular paradigm rather than a legacy artifact, while L1 represents an architectural convergence across speech-LLM tasks.

**2. T×I×R Interaction Ontology: Formalizing temporal relation, intent, and system policy**
To characterize what interaction types a system must handle, the paper defines an interaction moment as an orthogonal triple $(T, I, R)$. The **Temporal axis ($T$)** defines 5 physical alignment classes: $T1$ (Sequential turn), $T2$ (Latched zero-gap $<200$ ms), $T3$ (Overlap-onset), $T4$ (Sustained concurrent speech), and $T5$ (Bilateral silence). The **Intent axis ($I$)** articulates 7 communicative purposes: $I1$ (Information delivery), $I2$ (Backchannel / listener acknowledgement "uh-huh"), $I3$ (Mid-turn repair / clarification), $I4$ (Floor-claim / interruption), $I5$ (Floor-yield), $I6$ (Disfluency / hesitation), and $I7$ (Third-party speech / acoustic noise). The **Response axis ($R$)** formalizes 6 system actions: $R1$ (Continue speaking), $R2$ (Stop and listen / yield floor), $R3$ (Wait for utterance completion), $R4$ (Initiate proactive backchannel), $R5$ (Filter out and ignore), and $R6$ (Initiate spoken response). Among the nominal 210 cells, six "acid-test" cells are isolated to stress-test systems: Standard Turn $(T1, I1, R6)$, Latched Zero-gap $(T2, I1, R6)$, Cooperative Barge-in $(T3, I4, R2)$, Backchannel During System Speech $(T3, I2, R1)$, Third-Party Noise Rejection $(T3, I7, R5)$, and Long Silence Hesitation $(T5, I6, R3)$. This ontology allows failures to be identified precisely—e.g., differentiating whether an agent cannot process concurrent speech or merely confuses backchannels with floor-claims.

**3. Five-State Decision State Machine: Dynamic turn tracking across continuous interactions**
The paper formulates an operational finite-state machine (FSM) comprising 5 discrete states—`IDLE` (no speech), `LISTEN` (user speaking, system encoding), `SPEAK` (system speaking, user silent), `WAIT` (system paused mid-turn monitoring user disfluency/hesitation), and `DUAL` (both channels simultaneously active and mutually integrated)—connected by 11 formal transitions ($\tau_1 \sim \tau_{11}$). Transitions are partitioned into Onset transitions ($\tau_1, \tau_2$), Turn-handoff transitions ($\tau_3 \sim \tau_7$), and Overlap transitions ($\tau_8 \sim \tau_{11}$). Specifically, when overlap occurs during system generation ($T3$), the system moves from `SPEAK` to `DUAL` via $\tau_8$; inside `DUAL`, the system must resolve the user's intent: if an $I4$ floor-claim is detected, it executes $R2$ and yields to `LISTEN` via $\tau_9$; if an $I2$ backchannel is identified, it executes $R1$ and smoothly returns to `SPEAK` via $\tau_{10}$; if $I7$ non-addressed third-party audio is detected, it executes $R5$ to ignore the audio and returns to `SPEAK` via $\tau_{11}$. This state machine operationalizes full-duplex behavior into testable single-step invariants and proves that half-duplex baselines collapse $\tau_8$ unconditionally into an immediate yield.

**4. Realization Gap Formulation & Strict Stop-Latency Audit Protocol**
Addressing the conflation between theoretical capacity and empirical mastery, the authors separate evidence into E1 (architecturally reachable), E2 (source-paper claimed), and E3 (independently measured under a unified protocol). They define the discrepancy between E1 and E3 as the **Realization Gap**. To rigorously benchmark timing without counting non-speaking intervals as spuriously low latency, the paper introduces a strict screening metric:
$$\text{Strict Stop-latency} = t_{\text{speech\_stop}} - t_{\text{user\_interruption\_onset}}$$
Evaluated trials must pass a strict pre-interruption speech activity screen: $\ge 40\%$ active speech frames in the preceding 500 ms and $\ge 60\%$ in the preceding 100 ms. Trials where the system fails to stop within 2.0 seconds are retained as right-censored (Cens.) rather than dropped, preventing systems from artificially deflating their median stop latencies by failing to yield the floor.

## Key Experimental Results

### Main Results: Independent FDB v1.5 Behavioral Evaluation (E3)
Evaluated across 498 paired scenarios (200 interruptions, 98 backchannels, 100 talking-to-others, 100 background-speech) under the official Full-Duplex-Bench v1.5 behavior protocol scored by an automated GPT-4o judge. Interruption requires addressing interrupting content (`C_RESPOND`), while backchannel, talking-to-others, and background speech require resuming the original response without redirection (`C_RESUME`).

| System | Architecture Layer | Interruption Respond (%)<br/>$(T3, I4, R2)$ | Backchannel Resume (%)<br/>$(T3, I2, R1)$ | Talking-to-Others Resume (%)<br/>$(T3, I7, R5)$ | Background Speech Resume (%)<br/>$(T3, I7, R5)$ |
|---|---|---|---|---|---|
| **Fun-Audio-Chat** | L2 Token-level | 71.5 | 95.9 | 7.0 | 9.0 |
| **Covo-Audio-Chat** | L2 Token-level | 81.0 | 98.0 | 40.0 | 11.0 |
| **Moshi** | L2 Token-level | 61.0 | 4.1 | 14.0 | 7.0 |
| **Mini-Omni2**† | L2 Token-level | 36.7 | 85.6 | 56.6 | 30.6 |

*Note: † Mini-Omni2 completed 493/498 valid scenarios and relies on a keyword interruption trigger ("Stop Omni").*

### Strict Stop-Latency Audit (E3)
Evaluated on the 200 interruption candidates, tracking the reaction time from user speech onset to system speech cessation among systems providing valid streaming audio outputs.

| System | Architectural Sub-Design | Candidates | Eligible (Elig.) | Stopped | Censored (Cens.) | Stop Success (%) | P50 Latency (ms) | P90 Latency (ms) |
|---|---|---|---|---|---|---|---|---|
| **Moshi** | L2 Parallel-stream (80 ms) | 200 | 61 | 59 | 2 | 96.7% | 341 | 1000 |
| **DuplexCascade** | L0 Modular baseline | 200 | 15 | 11 | 4 | 73.3% | 612 | 1263 |
| **Freeze-Omni** | L1 Hidden-state (160 ms chunk) | 200 | 64 | 49 | 15 | 76.6% | 897 | 1708 |

### Key Findings
- **Backchannel resilience diverges by ~24× despite identical architectural reach**: Although Moshi, Fun-Audio-Chat, and Covo-Audio-Chat all feature L2 token-level architectures theoretically capable of simultaneous listening and speaking, Moshi resumes speaking in only 4.1% of backchannel scenarios (mistaking nearly all user acknowledgements for floor-claims and yielding immediately). In stark contrast, Covo-Audio-Chat (98.0%) and Fun-Audio-Chat (95.9%) reliably ignore backchannels and preserve conversational flow. This empirical chasm proves that architectural capability (E1) does not imply behavioral mastery (E3).
- **Non-addressed speech is a universal systemic failure**: Across all evaluated models, resilience against background noise and talking-to-others is consistently dismal (7.0%–14.0% resume rate, with Covo-Audio reaching only 40.0%). The root cause traced in the training data audit is that public multi-turn dialogue corpora (Fisher, Switchboard, CANDOR) completely lack negative non-addressed speech samples ($T3 \cdot I7$), leaving open-source models helpless in noisy environments.
- **Architectural layer does not dictate output reaction latency**: L2 parallel streaming enables Moshi to achieve a median stop-latency of 341 ms, whereas L1 Freeze-Omni achieves 897 ms and L0 DuplexCascade achieves 612 ms. The operational timing is fundamentally governed by execution granularity (frame-level vs. chunk-bounded) and output token buffering rather than the nominal L-layer alone.

## Highlights & Insights
- **Formulation of the Data Bottleneck Thesis**: The paper demonstrates that within L0–L2 systems, training data cell-coverage sets the ceiling of full-duplex behavior, while architecture merely determines the conversion efficiency (gain). Current models fail on sustained concurrent speech ($T4$) and third-party rejection ($T3 \cdot I7$) precisely because public corpora are almost completely devoid of these interaction cells.
- **Disambiguation of Active Evaluation Suites**: The audit clearly separates Lin et al.'s Full-Duplex-Bench (FDB v1–v3, focusing on interaction cell metrics and multi-turn behavioral examiners) from Peng et al.'s FD-Bench (a pipeline configurator for latency and stress-testing), establishing vital citation and methodological hygiene for spoken language modeling.
- **Roadmap for L3 Representation-Level Architectures**: The authors outline three concrete technical paths to bridge the empty L3 frontier: continuous-latent autoregressive streaming with flow-matching/diffusion heads (bypassing RVQ codebooks), JEPA-style dual-stream context prediction, and world-model-conditioned latent dialogue state representations.

## Limitations & Future Work
- **Partial E3 Coverage Due to Closed Implementations**: Independent behavioral and latency audits were strictly feasible only on 4 open-weight systems with runnable dual-channel streaming inference; several proprietary industrial systems (e.g., GPT-4o voice, Gemini Live) remain auditable only through self-reported paper claims (E2).
- **Static Evaluation vs. Dynamic Adaptive Opponents**: Current benchmarks (such as FDB v1.5) rely on static, pre-recorded audio injections that do not adapt dynamically to system actions, falling short of evaluating genuine bidirectional human conversational dance.
- **Computational Latency of Continuous L3 Heads**: While continuous-latent architectures represent the theoretical holy grail of full-duplex interaction, current streaming diffusion or flow-matching decoders struggle to achieve real-time inference within strict 200–300 ms acoustic budgets.

## Related Work & Insights
- **vs. WavChat (Ji et al., 2024)**: WavChat organizes systems along a simple cascaded vs. end-to-end axis and treats full-duplex as a binary feature; this survey introduces the L0–L3 hierarchy, proving that decision depth is orthogonal to whether the model is modular or monolithic.
- **vs. Chen & Yu (2025)**: Chen & Yu classify systems along an engineered vs. learned axis; this work introduces the $T \times I \times R$ ontology and 5-state FSM, providing a rigorous mathematical grounding for fine-grained failure modes like backchannel yielding.
- **vs. Full-Duplex-Bench v1.5 (Lin et al., 2026b)**: While FDB v1.5 provided the empirical scenario generator, this survey formalizes the underlying theory, connects the scenarios to explicit ontology cells, and contributes the strict eligibility/censoring screening protocol for stop latency.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first unified, multi-dimensional taxonomy and state-machine formulation that resolves the widespread ambiguity across academic and industrial full-duplex claims.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Conducts an extensive literature audit of dozens of systems combined with a rigorous, independent 498-scenario empirical audit under unified testing and latency-censoring rules.
- Writing Quality: ⭐⭐⭐⭐⭐ Outstanding conceptual clarity, rigorous formalization, dense technical argumentation, and highly effective analytical categorization.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable reference manual and diagnostic compass for anyone building, training, or evaluating next-generation spoken dialogue agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Full-Duplex-Bench-v2: A Multi-Turn Evaluation Framework for Duplex Dialogue Systems with an Automated Examiner](../../ACL2026/audio_speech/full-duplex-bench-v2_a_multi-turn_evaluation_framework_for_duplex_dialogue_syste.md)
- [\[NeurIPS 2026\] Decoupling Conversational Dynamics in Full-Duplex Spoken Models through Reinforcement Learning](../../NeurIPS2026/audio_speech/decoupling_conversational_dynamics_in_full-duplex_spoken_models_through_reinforc.md)
- [\[ICML 2026\] The Silent Thought: Modeling Internal Cognition in Full-Duplex Spoken Dialogue Models via Latent Reasoning](../../ICML2026/audio_speech/the_silent_thought_modeling_internal_cognition_in_full-duplex_spoken_dialogue_mo.md)
- [\[ICLR 2026\] Can Speech LLMs Think while Listening?](../../ICLR2026/audio_speech/can_speech_llms_think_while_listening.md)

</div>

<!-- RELATED:END -->

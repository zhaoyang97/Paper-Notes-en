---
title: >-
  [Paper Note] Cube Bench: A Controlled Diagnostic for Spatial and Sequential Reasoning in Multimodal Large Language Models
description: >-
  [EMNLP 2026][LLM Reasoning][Spatial Reasoning] This paper presents Cube Bench, a controlled diagnostic built on the Rubik's Cube with deterministic transitions and oracle distances. Across eight MLLMs, it demonstrates that models lack genuine multimodal fusion benefits, single-step causal forecasting collapses at depth 3, and self-reflection fails to recover from mistakes (P(1)=0 across all models).
tags:
  - "EMNLP 2026"
  - "LLM Reasoning"
  - "Spatial Reasoning"
  - "Multimodal LLM"
  - "Sequential Decision Making"
  - "Self-Reflection"
date: 2026-11-10
content_hash: 5c7aee7c672f4e02
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/cube_bench_a_controlled_diagnostic_for_spatial_and_sequential_reasoning_in/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/cube_bench_a_controlled_diagnostic_for_spatial_and_sequential_reasoning_in/) for clean math rendering, diagrams, and cross-venue search.

# Cube Bench: A Controlled Diagnostic for Spatial and Sequential Reasoning in Multimodal Large Language Models

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1259/)  
**Code**: [https://github.com/dana-23/cube-bench](https://github.com/dana-23/cube-bench)  
**Area**: LLM Reasoning  
**Keywords**: Spatial Reasoning, Multimodal LLMs, Sequential Decision Making, Self-Reflection, Rubik's Cube  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/cube_bench_a_controlled_diagnostic_for_spatial_and_sequential_reasoning_in/](https://en.papernotes.org/EMNLP2026/llm_reasoning/cube_bench_a_controlled_diagnostic_for_spatial_and_sequential_reasoning_in/)  

## TL;DR
Cube Bench provides an oracle-scored diagnostic built on the Rubik's Cube with deterministic transitions and exact distances-to-solved, demonstrating that current MLLMs fail to benefit from vision-text fusion, experience depth collapse in causal forecasting, and cannot self-correct after mistakes (with immediate recovery rates universally dropping to zero).

## Background & Motivation
Recent multimodal large language models (MLLMs) are credited with three core capabilities that underpin contemporary claims of artificial agency: they fuse vision and text into unified representations rather than treating them as uncoordinated parallel streams, forecast the physical consequences of actions before execution, and recover from operational errors via self-reflection. A fourth assumption is rarely stated explicitly but remains load-bearing across every agentic system built on these backbones: that robust single-step perception and reasoning competencies transfer smoothly into competent multi-step execution. These four premises justify architectural paradigms, multimodal pretraining objectives, and downstream agentic deployments across both academia and industry.

However, existing evaluation methodologies are structurally incapable of adjudicating these foundational assumptions. Synthetic visual question-answering suites (such as CLEVR and GQA) and natural-image spatial relation probes (such as VSR) evaluate models strictly on static, frozen scenes without coupling perception to dynamic transition models, never providing intermediate progress signals toward an objective, and never allowing local errors to compound over time. Conversely, open-web and embodied agent benchmarks introduce long horizons but collapse perceptual recognition, high-level planning, contextual retrieval, and motor execution failures into a single aggregate success score; furthermore, non-deterministic web environments and fragile toolchains introduce severe evaluation noise that obstructs causal attribution. The multimodal community lacks a controlled instrument capable of isolating precisely where—along the perceive-forecast-act-reflect-recover decision loop—a model's reasoning chain ruptures.

To resolve this impasse, this work introduces Cube Bench, a controlled behavioral diagnostic grounded in the combinatorial mechanics of the Rubik's Cube. The Rubik's Cube exhibits four unique properties absent from unstructured agent suites: a lossless and exact deterministic transition model, oracle distance-to-solved metrics computed via optimal IDA* solvers (God's Number), symmetrically paired authoritative representations (unfolded 2D planar cube-nets and canonical text state strings), and a compact discrete action set permitting rigid answer-position balancing. **Core idea: decompose the complete multimodal perceive-forecast-act-reflect-recover decision loop into seven oracle-scored diagnostic probes with rigorous fairness controls, exposing the exact mechanical failure points of spatial reasoning and sequential error recovery while eliminating environmental noise.**

## Method

### Overall Architecture
The Cube Bench diagnostic pipeline operationalizes the five core cognitive phases: Perceive, Forecast, Act, Reflect, and Recover. Starting from a solved cube state, the environment applies deterministic scrambles under the Face Turn Metric (FTM) to establish controlled depth configurations $d \in \{1, \dots, 5\}$. Every state is rendered as an unfolded 2D net diagram alongside a canonical string serialization. The RubikOptimal oracle solver (implementing IDA* search over symmetry-reduced pattern database pruning tables) calculates the exact shortest-path distance to the solved state $d(s)$ at every decision juncture. The protocol comprises seven isolated, sequential tests executed under strict parsing contracts and deterministic slot balancing.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Cube State Generation<br/>FTM Scrambling + Dual Modality Pairing"] --> B["Stage 1: Perception Floor Controls<br/>Face Reconstruction & Verification"]
    B --> C["Stage 2: Single-Step Fusion & Causal Probing<br/>Move Prediction & Causal Move-Effect"]
    C --> D["Stage 3: Closed-Loop Multi-Step Execution<br/>Step-by-Step Control with Oracle Feedback"]
    D --> E["Stage 4: Reflection Mechanism Ablation<br/>Reflection-Guided Re-Answering"]
    E --> F["Stage 5: Error Recovery Dynamics<br/>Learning Curve & Trajectory Recovery"]
    F --> G["Oracle Diagnostic Ledger<br/>P(1) Collapse · Fusion Disconnect · Local Decoupling"]
```

### Key Designs

**1. Perception Floor Calibration: Isolating Behavioral Breakdown from Visual Deficits**

To ensure that downstream planning failures are not misattributed to elementary visual recognition errors, Cube Bench establishes two perception controls: Face Reconstruction (Test 1) and Cross-Modal Verification (Test 2). In Face Reconstruction, models extract the $3\times 3$ grid of sticker colors on the Front face from the 2D cube net. In Cross-Modal Verification, models perform balanced binary verification (Yes/No, 50/50 prior) deciding whether a text description matches the image, where mismatches are generated strictly by perturbing the Front face via one of 15 valid turns. This design establishes an empirical ceiling for visual recognition; frontier models achieving near-ceiling accuracy (>95% balanced verification) guarantee that subsequent failures in prediction and recovery stem entirely from behavioral and reasoning deficits rather than perceptual artifacts.

**2. Single-Step Fusion and Causal Forecasting: Uncovering Modality Interference and DECREASE Blindness**

To assess whether models truly synthesize visual and textual signals, Optimal Move Prediction (Test 3) evaluates single-step solving ($d=1$) across three isolated conditions: Image-only (I), Text-only (T), and Image+Text (I+T), utilizing a four-option multiple-choice format with cyclic round-robin letter balancing. Concurrently, Causal Move-Effect (Test 4) tasks models with predicting whether applying a candidate move will INCREASE, DECREASE, or cause NO_CHANGE to the oracle distance $d(s)$. Scored via chance-corrected Cohen's $\kappa$:
$$\kappa = \frac{P_o - P_e}{1 - P_e}$$
where $P_o$ is observed accuracy and $P_e$ is chance agreement based on empirical marginals. This isolates true causal dynamics from depth-dependent prior shifts, revealing that seven of eight models suffer from severe "DECREASE blindness"—a systematic bias that misidentifies distance-reducing moves as increasing distance.

**3. Multi-Step Closed-Loop Control with Replay-Controlled Trajectory Ablation: Disentangling State Tracking from Context**

In Closed-Loop Step-by-Step Execution (Test 5), models navigate scrambles of depth $d \in \{1, 2, 3, 4, 5\}$ by selecting one move per step, receiving the resulting physical state after each action. Performance is benchmarked using Teacher Adherence (TA%, percentage of actions matching optimal solver transitions) and Perfect-Solve%. To rigorously determine whether poor planning stems from lack of temporal history, an explicit history ablation provides the full trajectory $(s_0, a_0, \dots, s_t)$ versus the Markov state $s_t$, utilizing an exact first-move replay mechanism so both conditions face identical states at step 2. This isolates pure sequential spatial planning from conversational memory retention.

**4. Factorial Self-Reflection Ablation: Exposing Heuristic Answer Exclusion over True Re-Derivation**

To evaluate Claim 3 (recovery via reflection), Reflection-Guided Re-Answering (Test 6) establishes a $2\times 2$ factorial ablation on uncorrected drafts. The benchmark orthogonally manipulates two factors: asserting that the prior answer was incorrect (`assert_incorrect`), and revealing the model's previously chosen letter (`reveal_choice`). The evaluation decomposes post-reflection performance into Error-Fix Rate (EFR) and Overthink Rate (OTR, the proportion of initially correct answers flipped to incorrect):
$$\text{EFR} = \frac{1}{|I_W|} \sum_{i \in I_W} a_{i,2}, \quad \text{OTR} = \frac{1}{|I_C|} \sum_{i \in I_C} (1 - a_{i,2})$$
This reveals that self-reflection without gold supervision triggers pathological exclusion behavior, where models simply treat previous choices as banned options and uniformly redistribute probability across the remaining distractors.

**5. Oracle-Guided Trajectory Recovery Dynamics: Quantifying Immediate Repair Collapse**

In Learning Curve / Recovery (Test 7), whenever a model deviates from the optimal path during a $d=3$ rollout, the environment initiates a dedicated recovery episode granting a budget of 6 attempts. Each attempted move is physically applied, allowing the model to observe the real consequences of its actions. The benchmark records Solve Rate (SR), immediate recovery rate $P(1)$, and near-immediate recovery rate $P(\le 3)$. By evaluating the model's ability to re-enter a solving trajectory, this design empirically tests the implicit assumption that local, single-step proficiency implies multi-step recovery.

### Benchmark & Evaluation Protocol
The benchmark evaluates eight MLLMs across five vendors, spanning 7B open-weights to closed-source frontier systems: Gemini 2.5 Pro (Google), Claude Sonnet 4.5 (Anthropic), Gemma 3-27B (Google), GLM-4.5V (Z.ai), Llama 4-Scout-17B:16E (Meta), Qwen2.5-VL-7B/32B-Instruct (Alibaba), and the reasoning-tuned Qwen3-VL-Thinking 30B (Alibaba).

All models operate under greedy decoding ($T=0$) with unified prompt templates and strict output regex validation (`<ANSWER> X </ANSWER>`), where format violations count as incorrect without retry attempts. Gemini 2.5 Pro was provisioned with an 8,192 thinking-token budget. In Tests 1–5, $N=100$ for open-weight models and $N=50$ for frontier models, with frontier evaluation sets forming an exact prefix of the open-weight sets to preserve paired evaluation.

## Key Experimental Results

### Main Results
The experimental findings across modalities, causal forecasting, and multi-step recovery demonstrate significant empirical decoupling and unexpected degradation patterns across frontier models.

**Table 1: Single-Step Optimal Move Prediction and Causal Move-Effect Performance ($d=1 \sim 3$)**

| Model | I+T Acc (%) | I Acc (%) | T Acc (%) | Image Gain $\Delta_{\text{img}}$ | Causal $\kappa$ ($d=1$) | Causal $\kappa$ ($d=2$) | Causal $\kappa$ ($d=3$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gemma 3-27B | 33.0 | 27.0 | 31.0 | +2.0 | -0.025 | -0.027 | -0.099 |
| GLM-4.5V | 31.0 | 21.0 | 28.0 | +3.0 | 0.001 | -0.086 | -0.101 |
| Llama 4-Scout 17B | 18.0 | 16.0 | 25.0 | -7.0 | -0.084 | -0.079 | -0.084 |
| Qwen2.5-VL-7B | 19.0 | 18.0 | 26.0 | -7.0 | 0.002 | 0.001 | 0.009 |
| Qwen2.5-VL-32B | 28.0 | 27.0 | 26.0 | +2.0 | -0.074 | 0.040 | 0.086 |
| Qwen3-VL-Thinking 30B | 23.0 | 19.0 | 32.0 | -9.0 | -0.029 | -0.034 | 0.022 |
| Gemini 2.5 Pro | 96.0 | 92.0 | 80.0 | **+16.0** | **0.680** | **0.475** | **0.439** |
| Claude Sonnet 4.5 | 64.0 | 52.0 | 66.0 | **-2.0** | 0.376 | 0.076 | 0.023 |

*Note: $\Delta_{\text{img}} = \text{Acc}_{\text{I+T}} - \text{Acc}_{\text{T}}$. Chance baseline for Cohen's $\kappa$ is $0.00$.*

**Table 2: Closed-Loop Post-Error Recovery Dynamics ($d=3$, 6-Attempt Budget, $N=50$)**

| Model | Solve Rate SR (%) | Wilson 95% CI | Immediate Recovery $P(1)$ | Near-Immediate $P(\le 3)$ | Median @ Solved | Mean Attempts @ All |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Gemini 2.5 Pro | **40.00** | [27.61, 53.82] | **0.00** | 0.40 | 3.00 | 4.80 |
| Qwen2.5-VL-7B | 8.00 | [3.15, 18.84] | **0.00** | 0.04 | 4.50 | 5.88 |
| Llama 4-Scout 17B | 6.00 | [2.06, 16.22] | **0.00** | 0.00 | 6.00 | 5.98 |
| Gemma 3-27B | 4.00 | [1.10, 13.46] | **0.00** | 0.04 | 3.00 | 5.88 |
| Claude Sonnet 4.5 | 4.00 | [1.10, 13.46] | **0.00** | 0.02 | 3.50 | 5.90 |
| GLM-4.5V | 2.00 | [0.35, 10.50] | **0.00** | 0.02 | 2.00 | 5.92 |
| Qwen3-VL-Thinking 30B | 2.00 | [0.35, 10.50] | **0.00** | 0.01 | 5.00 | 5.94 |
| Qwen2.5-VL-32B | 0.00 | [0.00, 7.14] | **0.00** | 0.00 | N/A | 6.00 |

### Ablation Study

**Table 3: Reflection-Guided Re-Answering Ablation (Redacted vs. Unredacted Oracle)**

| Model | Sample $N$ | Redacted $\Delta$ | Redacted EFR (%) | Redacted OTR (%) | Unredacted $\Delta$ | Unredacted EFR (%) | Unredacted OTR (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gemma 3-27B | 100 | 0.0 | 30.00 | 70.00 | +52.0 | 81.69 | 20.69 |
| GLM-4.5V | 25 | -20.0 | 6.25 | 66.67 | +64.0 | 100.00 | 0.00 |
| Llama 4-Scout 17B | 50 | +14.0 | 20.00 | 40.00 | +90.0 | 100.00 | 0.00 |
| Qwen2.5-VL-7B | 100 | +11.0 | 30.00 | 65.00 | +42.0 | 59.04 | 41.18 |
| Qwen2.5-VL-32B | 100 | +10.0 | 34.67 | 64.00 | +48.0 | 71.79 | 36.36 |
| Qwen3-VL-Thinking 30B | 50 | +6.0 | 27.78 | 50.00 | +50.0 | 71.79 | 27.27 |
| Gemini 2.5 Pro | 50 | -30.0 | 71.43 | 46.51 | — | — | — |
| Claude Sonnet 4.5 | 100 | **-63.0** | 19.23 | **91.89** | — | — | — |

In Claude Sonnet 4.5's $2\times 2$ reflection decomposition ($N=50$ per cell, 37 initially correct items):
- Revealing the prior choice (`reveal=T`) produced extreme OTR rates of 91.9% (when asserting an error) and 86.5% (when never asserting an error), with all paired reveal contrasts statistically significant ($p \le 2.7\times 10^{-4}$).
- Concealing the choice (`reveal=F`) reduced OTR to 35.1% and 37.8%, confirming that choice re-presentation, rather than error assertion, triggers abandonment.
- Re-answering choice distributions showed that Sonnet avoided its shown answer in 88%–98% of cases, spreading the new answer uniformly over the remaining three options ($\chi^2(2)$ non-significant, $p \ge 0.38$).

### Key Findings
1. **Multimodal Fusion is Largely Illusory**: Across eight evaluated models, only Gemini 2.5 Pro demonstrates canonical fusion where $\text{I+T} > \text{I} > \text{T}$ with an image gain of +16 points. Four models—including Claude Sonnet 4.5 operating at 100% parse compliance—achieve higher accuracy on text-only than image+text. Removing the prompt clause declaring text authoritative in Table 4 amplified Sonnet's negative image contribution from -4 to -11 points, proving this is an inherent behavioral bias rather than an artifact of prompting.
2. **Universal Immediate Recovery Failure ($P(1) = 0$)**: Across all eight models from five different vendors, the immediate post-error recovery rate is exactly 0.00%. Even with a six-attempt budget, seven of the eight models achieve solve rates $\le 8\%$, with mean attempts clustering near the budget ceiling (5.88 to 6.00). Models fail through sequential budget exhaustion rather than quick trajectory re-entry.
3. **Severe Local-to-Multi-Step Dissociation**: Claude Sonnet 4.5 ranks second overall on single-step Move Prediction (text-only 66%), $d=1$ Teacher Adherence (66%), and $d=1$ Causal Forecasting ($\kappa = 0.376$), supported by ceiling perception. Yet upon entering recovery from a $d=3$ deviation, its solve rate drops to 4%, matching Gemma 3-27B (4%) and Llama 4-Scout (6%). This confirms that strong single-step reasoning does not compose into multi-step recovery.
4. **Causal Horizon Breakdown**: At $d=1$, pre-action Cohen's $\kappa$ tightly correlates with closed-loop Teacher Adherence across all eight models ($r=0.995$, 95% CI [0.969, 0.999]). However, by $d=3$ this relationship collapses: six open-weight models drop to chance-level $\kappa$, and Sonnet 4.5 loses 94% of its predictive signal ($\kappa=0.023$). Furthermore, seven models suffer from pronounced DECREASE blindness, predicting distance increases for 55%–75% of moves against a gold rate of 36%.

## Highlights & Insights
- **Turning a Combinatorial Classic into a Surgical Instrument**: Transforming the Rubik's Cube into a deterministic diagnostic environment eliminates the confounding variables of layout drift, stochastic web tooling, and ambiguous reward attribution that plague existing agent benchmarks.
- **Dismantling the Unsupervised Self-Correction Paradigm**: The $2\times 2$ factorial reflection ablation cleanly proves that models under self-reflection do not re-verify foundational principles; instead, they treat their own re-presented answers as negative constraints, randomly sampling from remaining alternatives and causing catastrophic overthinking (OTR up to 91.9%).
- **Generalizable Diagnostic Methodology**: The decoupled evaluation protocol—benchmarking perception ceiling first, followed by single-step causality, multi-step adherence, and recovery elasticity—provides a rigorous template for auditing robotic manipulation and tool-use agents.

## Limitations & Future Work
- **Domain Boundedness**: Cube Bench is restricted to a discrete, fully observable domain with horizon $d \le 5$ and 18 atomic actions. While this isolates mechanical failures cleanly, quantitative error rates cannot be directly mapped to partially observable, open-world embodied tasks.
- **Sample Scale Limitations in Frontier Ablations**: Due to Gemini 2.5 Pro's 86% draft accuracy, its Test 6 Error-Fix Rate (EFR) was evaluated over only 7 initially incorrect items; while its OTR is well-powered, EFR confidence intervals remain wide.
- **Future Test-Time Compute Extensions**: The continuous oracle distance metric $d(s)$ provides an exact, non-terminal reward signal that can serve as an ideal process supervision verifier (PRM) for tree search and parallel test-time compute scaling.

## Related Work & Insights
- **vs CLEVR / GQA / VSR**: Static visual reasoning suites isolate spatial perception on frozen images without dynamic transition models or cascading error propagation. Cube Bench introduces deterministic physics and state transitions, testing sequential spatial coherence over time.
- **vs WebArena / VisualWebArena**: Complex interactive web suites collapse perception, planning, and tool interaction into an entangled end-to-end success rate. Cube Bench eliminates platform non-determinism, enabling fine-grained attribution to specific decision stages.
- **vs Reflexion / Self-Refine**: Text-based reflection literature suggests that iterative prompting consistently improves performance. Cube Bench reveals that in the multimodal-action regime, unguided self-reflection induces severe overthinking and systematic option exclusion.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant utilization of group-theoretic oracle properties to build a surgically decoupled diagnostic for multimodal agents.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Full coverage of eight frontier and open-weight models with paired items, $2\times 2$ ablations, and chance-corrected statistics.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally rigorous prose, flawless mathematical definitions, and compelling empirical arguments.
- Value: ⭐⭐⭐⭐⭐ Decisively dismantles common assumptions regarding multimodal fusion and self-reflection, offering essential guidance for next-generation agent design.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] MARS: What Retrieval Signals Are Hidden in Multimodal Large Language Models for Text-Video Retrieval?](mars_what_retrieval_signals_are_hidden_in_multimodal_large_language_models_for_t.md)

</div>

<!-- RELATED:END -->

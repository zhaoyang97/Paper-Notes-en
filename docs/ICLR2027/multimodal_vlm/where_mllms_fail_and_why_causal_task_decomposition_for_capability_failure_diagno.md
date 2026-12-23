---
title: >-
  [Paper Note] Where MLLMs Fail and Why: Causal Task Decomposition for Capability Failure Diagnosis
description: >-
  [ICLR 2027][Multimodal VLM][Causal Task Decomposition] Proposes an SCM-based ternary intervention framework and the 33,000+-question CADET benchmark to disentangle intrinsic MLLM deficits from cascading prerequisite errors, revealing that supplying correct prerequisites eliminates 54% of cognitive errors and one critical prerequisite captures 84% of full-prerequisite gains.
tags:
  - ICLR 2027
  - Multimodal VLM
  - Causal Task Decomposition
  - Capability Failure Diagnosis
  - Structural Causal Model
date: 2026-12-18
content_hash: 784794a71aedbd7e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/multimodal_vlm/where_mllms_fail_and_why_causal_task_decomposition_for_capability_failure_diagno/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/multimodal_vlm/where_mllms_fail_and_why_causal_task_decomposition_for_capability_failure_diagno/) for clean math rendering, diagrams, and cross-venue search.

# Where MLLMs Fail and Why: Causal Task Decomposition for Capability Failure Diagnosis

**Conference**: ICLR 2027  
**arXiv**: [2609.38851](https://arxiv.org/abs/2609.38851)  
**OpenReview**: [https://openreview.net/forum?id=al2VWDI7lR](https://openreview.net/forum?id=al2VWDI7lR)  
**Area**: Multimodal VLM  
**Keywords**: Multimodal Large Language Models, Causal Task Decomposition, Capability Failure Diagnosis, Structural Causal Model, Diagnostic Benchmark  
**Web**: [https://en.papernotes.org/ICLR2027/multimodal_vlm/where_mllms_fail_and_why_causal_task_decomposition_for_capability_failure_diagno/](https://en.papernotes.org/ICLR2027/multimodal_vlm/where_mllms_fail_and_why_causal_task_decomposition_for_capability_failure_diagno/)  

## TL;DR
This paper introduces a structural causal model (SCM) framework with ternary input interventions and the 33,000+-question CADET benchmark to separate intrinsic MLLM capability deficits from cascading upstream errors, showing that correct prerequisites eliminate 54% of cognitive errors and a single high-leverage prerequisite recovers 84% of full-prerequisite gains.

## Background & Motivation
Multimodal large language models (MLLMs) are increasingly tested on compositional tasks that chain object perception, spatial layout estimation, cross-frame temporal tracking, and high-level cognitive reasoning. Standard benchmarks collapse all of these interdependent steps into a single end-to-end accuracy score, recording how often a model fails while obscuring where the failure originates. An incorrect answer on multi-view temporal ordering could reflect a genuine lack of temporal reasoning, or simply an upstream misjudgment of camera viewpoint. Without disentangling these sources, low accuracy on cognitive tasks is routinely misread as a reasoning deficit even when underlying perceptual and spatial steps are broken.

Existing diagnostic approaches either score decomposed sub-questions independently or inspect generated chain-of-thought (CoT) traces for the first erroneous step. Both remain purely observational and suffer from two structural flaws. First, a model's isolated sub-task answers and verbalized CoT steps need not reflect the computation it actually relies on during full-task inference. Second, co-occurrence between a failed sub-task and a failed final answer cannot quantify causal attribution or answer the counterfactual of whether fixing that prerequisite would rescue the outcome. Prior input-level interventions—such as supplying ground-truth intermediates or injecting false premises—test isolated conditions without a shared dependency graph or a principled measure of each prerequisite's causal necessity and sufficiency.

To turn MLLM evaluation from passive observation into a controlled experiment, the authors formalize each compositional task as an explicit, model-agnostic dependency graph and intervene on every prerequisite under three states (correct, incorrect, or unassisted). **Core idea: represent compositional multimodal tasks as structural causal models over atomic unit tasks, apply ternary input interventions to measure natural, intrinsic, and resilience capabilities (NC, IC, RC), and adapt probabilities of causation without monotonicity into N-Score and S-Score lower bounds that pinpoint where and why MLLMs fail.**

## Method

### Overall Architecture
The proposed diagnostic system pairs a formal causal framework with its benchmark instantiation, CADET. Each compositional task is first decomposed into atomic single-capability unit tasks linked by a directed acyclic structural causal model (SCM). At inference time, the framework applies ternary input interventions (injecting a verified correct answer, an incorrect answer, or nothing) to each target node's prerequisites to compute node-level capability metrics (NC, IC, RC) and edge-level causal contribution metrics (N-Score, S-Score). Iterative multi-step sub-tasks are further unfolded into Markov chains to track how capability and prerequisite sensitivity evolve with reasoning depth.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Compositional Multimodal Task<br/>Single-Image / Multi-Image / Video"] --> B["SCM-Based Task Decomposition<br/>Atomic Unit Tasks & Prerequisite DAG"]
    B --> C["Ternary Interventions & Capability Metrics<br/>Ai ∈ {1, 0, ∅} → NC / IC / RC"]
    C --> D["Non-Monotonic Causal Contribution Metrics<br/>4 State Contrasts → N-Score / S-Score"]
    D --> E["CADET Benchmark & Markov Chain Unfolding<br/>10 Tasks, 46 Units & Step-Wise Depth Analysis"]
    E --> F["Diagnose Intrinsic Deficits, Cascading Errors<br/>& High-Leverage Prerequisite Bottlenecks"]
```

### Key Designs

**1. SCM-Based Task Decomposition: Establishing a shared dependency graph across models**

Rather than relying on unfaithful model-generated reasoning traces, each compositional evaluation task is formalized as a structural causal model over unit-task variables $X_1, \dots, X_n$, where each node targets a single atomic capability and follows $X_i := f_i(\mathrm{Pa}(X_i), N_i)$, with $Y := X_n$ denoting the overall task outcome. Root nodes with empty parent sets ($\mathrm{Pa}(X_i)=\varnothing$) measure standalone foundational skills, non-root nodes explicitly depend on their declared prerequisites $\mathrm{Pa}(X_i)$, and unmodeled factors plus sampling stochasticity are absorbed into the noise variable $N_i$.

Because the SCM is defined by the task rather than by any individual model's trace, all evaluated MLLMs face identical controlled contrasts. The authors also note that the declared graph does not need to exhaustively capture every latent factor influencing model output: as long as declared prerequisites are explicitly set via external intervention, all remaining unmodeled factors stay in their natural regime, preserving the validity of the resulting interventional metrics and causal lower bounds.

**2. Ternary Interventions & Capability Metrics: Disentangling intrinsic skill, cascading errors, and robustness**

Because an MLLM's internal prerequisite state admits no faithful observational readout, the framework introduces an intervention-only exogeneity assumption in which conditioning on a prerequisite state is operationally identified with injecting it into the prompt. This motivates a ternary intervention space $A_i \in \{1, 0, \varnothing\}$: $A_i=1$ prepends the verified correct prerequisite answer as a structured JSON question-answer pair (and overlays corresponding visual annotations such as bounding boxes or paths when the ground truth is spatial); $A_i=0$ injects a randomly sampled plausible incorrect answer via text alone (leaving the image unmodified so the visual referent does not shift); and $A_i=\varnothing$ evaluates the task unassisted in its natural regime.

Setting all declared prerequisites of a target node $X_i$ homogeneously to state $a$ yields its causal capability $\mathrm{Cap}(X_i; a) := P(X_i=1 \mid do(\mathbf{A}_{\mathrm{Pa}(X_i)}=a))$, producing three complementary diagnostics: natural capability $\mathrm{NC}(X_i)=\mathrm{Cap}(X_i;\varnothing)$, intrinsic capability $\mathrm{IC}(X_i)=\mathrm{Cap}(X_i;1)$, and resilience capability $\mathrm{RC}(X_i)=\mathrm{Cap}(X_i;0)$. Decomposing total natural error $1-\mathrm{NC}$ into cascading error ($\mathrm{IC}-\mathrm{NC}$) and residual intrinsic error ($1-\mathrm{IC}$) directly separates upstream bottlenecks from genuine capability gaps, while comparing $\mathrm{RC}$ against $\mathrm{NC}$ reveals whether false premises degrade performance or unexpectedly act as structural scaffolding.

**3. Non-Monotonic Causal Contribution Metrics: Quantifying bottlenecks and repair leverage with N-Score and S-Score**

Node-level capability scores alone cannot identify which upstream prerequisite actually drives overall task success or failure. Drawing on Pearl's probabilities of causation—Probability of Necessity (PN) and Probability of Sufficiency (PS)—the authors account for a key empirical property of LLMs: monotonicity fails, because injecting an incorrect prerequisite can sometimes outperform providing no prerequisite ($\mathrm{RC} > \mathrm{NC}$). Dropping monotonicity and applying Fréchet inequalities yields observable, valid lower bounds on PN and PS for any ordered state contrast $(a, a')$:

$$\mathrm{N}_{(a,a')}(X_i, Y) := \max\left\{0,\; \frac{P(Y=1 \mid do(\mathbf{A}_{\mathrm{Pa}(Y)}=a)) - P(Y=1 \mid do(A_i=a', \mathbf{A}_{-i}=a))}{P(Y=1 \mid do(\mathbf{A}_{\mathrm{Pa}(Y)}=a))}\right\}$$

$$\mathrm{S}_{(a,a')}(X_i, Y) := \max\left\{0,\; \frac{P(Y=1 \mid do(A_i=a, \mathbf{A}_{-i}=a')) - P(Y=1 \mid do(\mathbf{A}_{\mathrm{Pa}(Y)}=a'))}{1 - P(Y=1 \mid do(\mathbf{A}_{\mathrm{Pa}(Y)}=a'))}\right\}$$

A crucial design choice is asymmetric control over the remaining prerequisites $\mathbf{A}_{-i}$: N-Score holds $\mathbf{A}_{-i}$ at the favorable state $a$ to measure the fraction of success lost when $X_i$ alone degrades to $a'$ (pinpointing vulnerability bottlenecks), whereas S-Score holds $\mathbf{A}_{-i}$ at the degraded state $a'$ to measure the fraction of failure recovered when $X_i$ alone upgrades to $a$ (pinpointing high-leverage repair targets). Whenever $|\mathrm{Pa}(Y)| > 1$, this asymmetry decouples N-Score and S-Score so they cannot be algebraically converted into one another. Restricting $\mathbf{A}_{-i}$ to homogeneous states also collapses evaluation cost from exponential $3^k$ to linear $3+6k$ runs per instance across all four contrasts $(1,0)$, $(1,\varnothing)$, $(\varnothing,0)$, and $(0,\varnothing)$—and only $2+2k$ runs for the primary $(1,\varnothing)$ contrast.

**4. CADET Benchmark & Markov Chain Unfolding: Spanning four capability categories and iterative depth**

To instantiate the framework, the authors build CADET, a newly human-annotated diagnostic benchmark of 10 unsaturated compositional tasks covering 1,144 final instances (after filtering 22.0% ambiguous candidates out of 1,467), 46 atomic unit tasks (16 root, 30 non-root), and over 33,000 unit-task questions across single-image, multi-image, and video inputs. Unit tasks span perception (15), spatial (12), temporal (10), and cognitive (9) categories. Over 130 raters produced all questions and closed-form visual/label annotations under two-rater iterative verification; 43 structured unit tasks are graded via exact match (resolving 98.03% of outputs directly, with Gemini 3.6 Flash as a 1.97% format fallback) and 3 free-form text unit tasks are judged for semantic equivalence by Gemini 3.6 Flash.

For tasks involving iterative sub-problems—Maze, Map Navigation, and Multistep Reasoning—the authors define Markov chain unit tasks that act as a single composite node in the task-level SCM but unfold into step-wise chains $X_1^{(1)} \to \dots \to X_p^{(T)}$ for fine-grained analysis. Because every non-initial step has a single parent ($|\mathrm{Pa}(X_j)|=1$), N-Score and S-Score collapse into a unified $\mathrm{NS}(a,a') = \max\{0, p_a - p_{a'}\}$ metric that tracks nonlinear capability decay and scaffolding effects over reasoning depth $t$.

### A Worked Example
Consider Multi-View Sequencing in CADET (Figure 1), where the final task $Y$ (task-6) asks for the temporal ordering of multi-view images and depends on five prerequisites: object localization ($X_1$), viewpoint estimation ($X_2$), distance comparison ($X_3$), motion detection ($X_4$), and interaction status identification ($X_5$). Under unassisted evaluation, interaction status ($X_5$) has the lowest standalone NC, while end-to-end accuracy on $Y$ is only 0.27. Rather than following the misleading intuition of fixing the weakest node $X_5$, causal contribution analysis identifies viewpoint estimation ($X_2$) as the dominant lever with the highest $S(1,\varnothing)$: supplying the correct answer for $X_2$ alone lifts overall accuracy from 0.27 to 0.65.

A complementary example appears in Music Note Counting. Under the $(1,\varnothing)$ contrast, its perception prerequisites exhibit low $N(1,\varnothing)$ (0.04–0.16) and high $S(1,\varnothing)$ (0.51–0.59), meaning omitting one prerequisite in an oracle context barely hurts while supplying it alone in the natural context rescues over half of all failures. Switching to the corruption contrast $(1,0)$ flips this profile dramatically: $N(1,0)$ surges to 0.27–0.73 while $S(1,0)$ drops to at most 0.02, demonstrating that a corrupted prerequisite is far more damaging than an omitted one.

## Key Experimental Results

### Main Results
The authors evaluate 12 frontier MLLMs across six model families (Gemini 3.1 Pro, Gemini 3.5 Flash, Gemini 3 Flash, Gemini 3.1 Flash-Lite, GPT-5.4, GPT-5.4 Nano, Grok 4.3, Gemma 4 31B, Gemma 4 26B, Qwen3.5-397B-A17B, Qwen3.6 27B, and Kimi K2.5). Category-level averages across all 12 models (Tables 6 and 8) show how correct and incorrect prerequisites reshape capability profiles:

| Category | Root / Non-Root Units | Root NC | Non-Root NC | Non-Root IC | Cascading Gain (IC−NC) | Non-Root RC | Resilience Shift (RC−NC) |
|---|---|---|---|---|---|---|---|
| Perception | 11 / 4 | 0.775 | 0.590 | 0.796 | +0.206 | 0.446 | -0.144 |
| Spatial | 3 / 9 | 0.627 | 0.556 | 0.671 | +0.115 | 0.439 | -0.116 |
| Temporal | 2 / 8 | 0.714 | 0.460 | 0.614 | +0.154 | 0.414 | -0.046 |
| Cognitive | 0 / 9 | — | 0.406 | 0.721 | +0.316 | 0.445 | +0.040 |
| **Overall Mean** | **16 / 30** | **0.740** | **0.490** | **0.688** | **+0.198** | **0.435** | **-0.054** |

Across individual models (Tables 7 and 9, representative subset), the top-4 SOTA models converge to nearly identical intrinsic ceilings while differing mainly in cascading losses:

| Model | Root NC | Non-Root NC | Non-Root IC | Non-Root RC | Perception IC | Cognitive IC |
|---|---|---|---|---|---|---|
| GPT-5.4 | 0.781 | 0.612 | 0.791 | 0.548 | 0.913 | 0.835 |
| Gemini 3.5 Flash | 0.839 | 0.595 | 0.783 | 0.532 | 0.889 | 0.839 |
| Gemini 3.1 Pro | 0.842 | 0.577 | 0.781 | 0.540 | 0.907 | 0.839 |
| Gemini 3 Flash | 0.811 | 0.528 | 0.757 | 0.435 | 0.879 | 0.796 |
| Qwen3.6 27B | 0.780 | 0.515 | 0.711 | 0.438 | 0.873 | 0.722 |
| Qwen3.5-397B | 0.749 | 0.487 | 0.647 | 0.410 | 0.808 | 0.695 |
| Kimi K2.5 | 0.708 | 0.483 | 0.652 | 0.360 | 0.698 | 0.682 |
| Gemma 4 31B | 0.752 | 0.475 | 0.689 | 0.448 | 0.825 | 0.696 |
| Grok 4.3 | 0.644 | 0.405 | 0.601 | 0.314 | 0.659 | 0.597 |
| GPT-5.4 Nano | 0.559 | 0.347 | 0.557 | 0.370 | 0.551 | 0.598 |

### Ablation Study
To isolate the effect of visual overlays and sub-question phrasing, the authors ablate intervention modality on Gemini 3.5 Flash and Gemma 4 31B across all 30 non-root unit tasks (Appendix D.4), alongside comparing single-prerequisite repair criteria (Section 5.3):

| Intervention Variant | Overall Non-Root | Perception | Spatial | Temporal | Cognitive | Note |
|---|---|---|---|---|---|---|
| Natural NC ($\varnothing$) | 0.53 | — | — | — | 0.44 | No prerequisite information provided |
| Question-only ($q$) | 0.58 | — | — | — | — | At most +0.06 over NC per category; mean $S(q,\varnothing)=0.05$ vs. $S(1,\varnothing)=0.26$ |
| Text-answer-only ($1_t$) | 0.71 | 0.84 | 0.70 | 0.66 | 0.71 | Captures most of the IC gain; preserves S-Score rankings for spatial/temporal/cognitive |
| Full correct IC ($1$) | 0.74 | 0.86 | 0.72 | 0.66 | 0.77 | Adds visual overlays, primarily boosting $S(1,\varnothing)$ on perception prerequisites |

| Single-Prerequisite Selection Rule | Overall Share of (IC−NC) Recovered | Pattern 2 Dense-Dependency Recovery | Note |
|---|---|---|---|
| Highest sufficiency ($\max S(1,\varnothing)$) | **84%** | **76%** | Supplying one critical prerequisite captures most of the full-prerequisite gain |
| Weakest standalone ($\min \mathrm{NC}$) | Substantially lower (~8 pp gap in Pattern 1) | **36%** | Lowest-accuracy prerequisite rarely aligns with the true causal bottleneck |

### Key Findings
- **Cascading errors invert the apparent capability ranking**: Under end-to-end NC, cognitive tasks rank lowest (0.406), inviting a misdiagnosis of weak reasoning. Supplying correct prerequisites lifts cognitive IC to 0.721 (second only to perception at 0.796), eliminating 54% of natural cognitive errors (0.32 of 0.59). In contrast, spatial (IC=0.671) and temporal (IC=0.614) retain 75% and 72% of their errors as residual intrinsic deficits, locating the more persistent MLLM bottlenecks there.
- **Non-monotonicity and structural scaffolding**: Incorrect prerequisites degrade all 12 models on perception and spatial tasks ($\mathrm{RC}<\mathrm{NC}$), yet slightly improve cognitive tasks in 10 of 12 models (all except GPT-5.4 and Kimi K2.5). In unfolded Markov chains, spatial Position nodes continue to require factual correctness at depth, whereas cognitive Action nodes see $\mathrm{NS}(0,\varnothing)$ climb from 0.12 ($t=1$) to 0.30 ($t\ge 14$) until $\mathrm{RC}\approx\mathrm{IC}$, indicating that explicit state conditioning itself acts as an increasingly valuable reasoning scaffold at deeper horizons.
- **Effective bottleneck sparsity and SOTA resilience**: Causal influence concentrates in one or two critical prerequisites per task, with strong inter-model rank agreement on $S(1,\varnothing)$ (mean Spearman $\rho=0.72$, rising to 0.85 among the top-4 SOTA models). On denser Pattern 2 tasks (averaging 5.25 parents), top-4 SOTA models pair lower oracle omission sensitivity (low N) with stronger single-point recovery (high S), whereas the remaining 8 models drift toward higher N and lower S.
- **Corruption hurts far more than omission**: Across all four capability categories, $N(1,0) > N(1,\varnothing)$, confirming that injecting a wrong prerequisite is consistently more destructive than leaving it unassisted.

## Highlights & Insights
- **Non-monotonic causal bounds with asymmetric control**: Rather than inheriting Pearl's monotonicity assumption—which breaks under LLM scaffolding effects—the paper derives Fréchet lower bounds and fixes $\mathbf{A}_{-i}$ asymmetrically for N-Score and S-Score. This cleanly decouples vulnerability from recoverability into two orthogonal, observable diagnostic axes.
- **Refuting the "fix the weakest sub-task" heuristic**: Showing that $\max S(1,\varnothing)$ recovers 84% of full-prerequisite gains overall (76% vs. 36% for $\min \mathrm{NC}$ in multi-parent Pattern 2 tasks) demonstrates that standalone sub-task accuracy is a poor proxy for causal leverage, directly informing targeted post-training and inference-time intervention priorities.
- **Linear-cost, model-agnostic diagnostic portability**: Homogeneous background reduction lowers per-instance cost from $3^k$ to $2+2k$ runs for the primary $(1,\varnothing)$ contrast, making the framework readily transferable to multi-step agent pipelines, RAG workflows, or code-generation stages without needing white-box model access.

## Limitations & Future Work
- **Black-box input-level scope**: Because interventions operate via prompt injection, the metrics measure how models respond to contextual prerequisite information (adopting, verifying, or overriding it) rather than probing internal representations; combining CADET with activation patching is an open direction.
- **Randomly sampled incorrect premises**: Using uniformly sampled plausible errors for $A_i=0$ ensures model-independent comparability, but does not distinguish benignly implausible distractors from realistic, high-confidence model hallucinations.
- **Manual SCM construction cost**: Authoring 10 task SCMs and 33,000+ unit-task questions required over 130 human raters and two-stage verification; automating task decomposition and closing the diagnostic loop into targeted RL or inference-time self-correction remain key next steps.

## Related Work & Insights
- **vs Sub-Question Decomposition & Step Verification (e.g., Press et al., Let's Verify Step by Step)**: Observational sub-task scoring and CoT error localization suffer from unfaithful reasoning traces and conflate correlation with causation; this paper replaces passive readouts with shared-SCM ternary interventions that quantify counterfactual recovery.
- **vs Single-Condition Input Interventions (e.g., MathVista oracle intermediates, HallusionBench false premises)**: Prior suites test either ground-truth hints or misleading context in isolation without explicit multi-parent dependency graphs; this framework unifies correct, incorrect, and natural states under a common SCM and quantifies per-prerequisite necessity and sufficiency.
- **vs Activation Patching & Agent Trajectory Replay (e.g., ROME, CausalFlow, DoVer)**: Internal patching requires white-box weights and trajectory replay targets single-run execution logs; operating at the task-SCM input level works seamlessly across proprietary APIs and open-weight MLLMs alike.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Unifies structural causal models, ternary input interventions, and non-monotonic probability-of-causation bounds into a principled MLLM failure-diagnosis framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Pairs a freshly human-annotated 33,000+-question benchmark with 12 frontier models, four state contrasts, Markov-chain depth analyses, and modality/question-only ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Formal definitions, proofs, intuitive examples, and empirical findings are tightly woven with clear, disciplined claims.
- Value: ⭐⭐⭐⭐⭐ Overturns the common assumption that low end-to-end MLLM scores primarily reflect cognitive reasoning deficits, offering concrete guidance for spatial/temporal post-training and high-leverage inference interventions.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Where-OPD: Spatially Guided On-Policy Self-Distillation of MLLMs with Synthetic Scenes](where-opd_spatially_guided_on-policy_self-distillation_of_mllms_with_synthetic_s.md)
- [\[ACL 2026\] From Heads to Neurons: Causal Attribution and Steering in Multi-Task Vision-Language Models](../../ACL2026/multimodal_vlm/from_heads_to_neurons_causal_attribution_and_steering_in_multi-task_vision-langu.md)
- [\[CVPR 2026\] Parameter-Efficient Adaptation for MLLMs via Implicit Modality Decomposition](../../CVPR2026/multimodal_vlm/parameter-efficient_adaptation_for_mllms_via_implicit_modality_decomposition.md)
- [\[ICLR 2026\] How Do Medical MLLMs Fail? A Study on Visual Grounding in Medical Images](../../ICLR2026/multimodal_vlm/how_do_medical_mllms_fail_a_study_on_visual_grounding_in_medical_images.md)
- [\[ICLR 2026\] Multimodal Prompt Optimization: Why Not Leverage Multiple Modalities for MLLMs](../../ICLR2026/multimodal_vlm/multimodal_prompt_optimization_why_not_leverage_multiple_modalities_for_mllms.md)

</div>

<!-- RELATED:END -->

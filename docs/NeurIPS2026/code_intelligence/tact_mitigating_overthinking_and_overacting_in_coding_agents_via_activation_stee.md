---
title: >-
  [Paper Note] TACT: Mitigating Overthinking and Overacting in Coding Agents via Activation Steering
description: >-
  [NeurIPS 2026][Code Intelligence][Activation Steering] TACT detects overthinking and overacting at the think-act boundary and steers residual stream activations back to the calibrated region without retraining or prompt changes.
tags:
  - Code Intelligence
  - Code Intelligence
  - Activation Steering
  - Coding Agents
  - Representation Engineering
date: 2026-10-27
content_hash: 9a84bf89374b0752
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/code_intelligence/tact_mitigating_overthinking_and_overacting_in_coding_agents_via_activation_stee/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/code_intelligence/tact_mitigating_overthinking_and_overacting_in_coding_agents_via_activation_stee/) for clean math rendering, diagrams, and cross-venue search.

# TACT: Mitigating Overthinking and Overacting in Coding Agents via Activation Steering

**Conference**: NeurIPS 2026  
**arXiv**: [2605.05980](https://arxiv.org/abs/2605.05980)  
**OpenReview**: [https://openreview.net/forum?id=hjaYclWRk0](https://openreview.net/forum?id=hjaYclWRk0)  
**Code**: To be released  
**Area**: Code Intelligence  
**Keywords**: coding agents, activation steering, agent drift, representation engineering, software engineering  
**Web**: [https://en.papernotes.org/NeurIPS2026/code_intelligence/tact_mitigating_overthinking_and_overacting_in_coding_agents_via_activation_stee/](https://en.papernotes.org/NeurIPS2026/code_intelligence/tact_mitigating_overthinking_and_overacting_in_coding_agents_via_activation_stee/)  

## TL;DR
Addressing agent drift in long-horizon coding tasks where agents repeatedly re-derive known facts (overthinking) or fire redundant tool calls (overacting), TACT projects residual stream activations at the reasoning-action boundary onto orthogonalized contrastive drift axes and adaptively pulls them back into the calibrated region at test time, boosting resolve rate by up to +5.8 pp on SWE-bench Verified while reducing execution steps by up to 26%.

## Background & Motivation
Autonomous language model agents solving complex software engineering tasks (such as SWE-bench) must navigate multi-file codebases, localize root causes, and synthesize valid patches across dozens or hundreds of interactive turns. Across extended rollouts, however, the dynamic allocation of compute between internal deliberation and external action exhibits acute fragility, frequently causing cumulative behavioral degradation over time—a phenomenon termed agent drift. This degradation typically surfaces as two recurring failure modes: overthinking, in which an agent repeatedly deliberates over already established conclusions, exhausting context length, delaying critical actions, and reinforcing erroneous hypotheses; and overacting, in which an agent prematurely issues tool calls without properly synthesizing recent observations, flooding the trajectory with redundant outputs and obscuring key evidence.

Prior efforts to mitigate these long-horizon failures operate almost exclusively at the external behavioral level outside the model. Paradigms like Reflexion, Self-Refine, Tree-of-Thoughts, Meta-reasoner, and explicit prompt-level reminders either intervene post-hoc after corrupted reasoning or redundant tool executions have already contaminated the conversation history, or require multi-attempt rollouts (such as AgentDebug requiring 1.4× to 1.7× rollout steps) that drastically inflate inference latency. Crucially, diagnosing these failures from final task outcomes alone is notoriously difficult: an agent that stalls due to premature action and one that fails from excessive internal deliberation can produce identical final failures, highlighting the need for step-level calibration tailored to the agent's internal state.

Drawing upon representation engineering, high-level behavioral traits have been shown to emerge as linear directions within transformer residual streams. This paper investigates whether the reasoning-action boundary (the canonical `</think>` token) directly reflects context-dependent miscalibration between thinking and acting. Rather than observing drift post-hoc, the core insight is that internal representations at the decision boundary separate linearly into failure modes versus calibrated behaviors. **The core idea is to formalize step-level agent drift as linearly separable directions in the transformer residual stream, extract orthogonalized failure axes via contrastive activation analysis, and steer out-of-band activations back to the calibrated region at test time without any fine-tuning or prompt modifications.**

## Method

### Overall Architecture
TACT (Think-Act Calibration via activation sTeering) consists of three sequential stages: trajectory annotation via an LLM-as-judge pipeline with a rolling state, contrastive drift axes extraction in the residual stream, and test-time dual-axis steering via forward hooks. In the annotation stage, an LLM-as-judge classifies each trajectory step as overthinking (OT), overacting (OA), or calibrated (CAL) while maintaining an audited rolling state. Next, per-step hidden states are captured at the `</think>` token across transformer layers, and balanced mean-difference directions are computed and orthogonalized via Gram-Schmidt. Finally, during live agent rollouts, a forward hook monitors the centered projection of activations at top layers, adaptively nudging out-of-band representations back toward the calibrated centroid.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Long-horizon Agent Trajectory<br/>Reasoning, Action, Observation tuples"] --> B["Stage 1: Rolling-State Trajectory Annotation<br/>Maintain KnownFacts & Progress with verification"]
    B --> C["Stage 2: Residual Stream Drift Axes Extraction<br/>Extract states at think boundary, balance mean-diff & orthogonalize"]
    C --> D["Stage 3: Test-time Dual-axis Activation Steering<br/>Forward hook computes projection drift & clamps or gates excess"]
    D --> E["Calibrated Action & Tool Execution<br/>Suppresses circular deliberation & redundant commands"]
```

### Key Designs

**1. Rolling-State Trajectory Annotation: Mitigating Long-Horizon Context Blindness**
Stateless judges cannot distinguish between productive investigation and circular repetition (e.g., re-reading an already inspected file versus reading a newly discovered dependency). TACT segments trajectories into chunks of $W=10$ steps and propagates an audited rolling state comprising two structured components: `KnownFacts` (cataloging inspected files, active hypotheses, code edits, test outcomes, and core discoveries) and `Progress` (tracking debugging stages, stagnation steps, and re-read counts). The annotation pipeline chains three specialized agents: a State Maintainer updates facts and progress indicators; a State Verifier audits the updated state against raw interaction logs to eliminate hallucinations, omissions, or contradictions via a reflective feedback loop; and an Annotator assigns step-level labels (OT, OA, or CAL) conditioned on the verified rolling state.

**2. Orthogonalized Residual Stream Drift Axes: Decoupling Overthinking and Overacting Representations**
To construct a geometric representation of agent miscalibration without mutual interference, TACT extracts hidden states $\mathbf{h}_{t}^{(\ell)} \in \mathbb{R}^d$ at the `</think>` token across all transformer layers. For each problem, balanced class-mean differences yield raw direction vectors pointing from calibrated behavior to overthinking ($\mathbf{v}_{\text{OT-vs-CAL}}^{(\ell)}$) and overacting ($\mathbf{v}_{\text{OA-vs-CAL}}^{(\ell)}$). Because empirical validation shows that overthinking achieves substantially higher per-problem separation AUC (peaking at 0.91 on layer 3 compared to 0.77 for overacting), TACT retains the normalized overthinking direction $\hat{\mathbf{v}}_{\text{OT}}^{(\ell)}$ as the primary axis, and orthogonalizes the overacting direction against it via Gram-Schmidt:

$$\hat{\mathbf{v}}_{\mathrm{OA}\perp}^{(\ell)} = \frac{\hat{\mathbf{v}}_{\mathrm{OA}\text{-}\mathrm{vs}\text{-}\mathrm{CAL}}^{(\ell)}-\left(\hat{\mathbf{v}}_{\mathrm{OA}\text{-}\mathrm{vs}\text{-}\mathrm{CAL}}^{(\ell)}\cdot\hat{\mathbf{v}}_{\mathrm{OT}}^{(\ell)}\right)\hat{\mathbf{v}}_{\mathrm{OT}}^{(\ell)}}{\left\|\hat{\mathbf{v}}_{\mathrm{OA}\text{-}\mathrm{vs}\text{-}\mathrm{CAL}}^{(\ell)}-\left(\hat{\mathbf{v}}_{\mathrm{OA}\text{-}\mathrm{vs}\text{-}\mathrm{CAL}}^{(\ell)}\cdot\hat{\mathbf{v}}_{\mathrm{OT}}^{(\ell)}\right)\hat{\mathbf{v}}_{\mathrm{OT}}^{(\ell)}\right\|_{2}}$$

TACT simultaneously calculates the empirical calibrated centroid $\boldsymbol{\mu}_{\text{CAL}}^{(\ell)}$ and per-axis projection standard deviation $\sigma_{\text{CAL},a}^{(\ell)}$ from calibrated training steps, establishing a standardized metric for cross-layer deviation.

**3. Test-time Dual-axis Activation Steering: Training-Free Forward Hook Calibration**
During inference rollouts, forward hooks are registered on the top-$K$ layers ($K=10$) selected by validation AUC on the primary axis. At each step's `</think>` token generation, the hook measures the centered scalar projection $p_{t,a}^{(\ell)} = (\mathbf{h}_{t}^{(\ell)} - \boldsymbol{\mu}_{\text{CAL}}^{(\ell)}) \cdot \hat{\mathbf{v}}_a^{(\ell)}$ along both axes. For calibrated band thresholds $\tau_{a,\ell} = k \cdot \sigma_{\text{CAL},a}^{(\ell)}$, three steering mechanisms are explored:
- Bidirectional Capping (TACT-Cap): Conservatively clamps out-of-band projections to $[-\tau_{a,\ell}, +\tau_{a,\ell}]$, leaving in-band steps untouched while pulling outliers strictly to the boundary;
- Additive Steering (TACT-Add): Uniformly shifts hidden states by $s \cdot (\hat{\mathbf{v}}_{\mathrm{OT}}^{(\ell)} + \hat{\mathbf{v}}_{\mathrm{OA}\perp}^{(\ell)})$ across all steps;
- Projection-Gated Steering (TACT-Gate): Fires conditionally when $|p_{t,a}^{(\ell)}| > \tau_{a,\ell}$ and scales the out-of-band excess by factor $\lambda$:

$$\mathbf{h}_{t}^{(\ell)} \leftarrow \mathbf{h}_{t}^{(\ell)} - \lambda \cdot \mathrm{excess}(p_{t,a}^{(\ell)}, \tau_{a,\ell})\,\hat{\mathbf{v}}_a^{(\ell)}$$

By applying corrections in constant time directly inside the forward pass, TACT eliminates the token overhead, prompt lengthening, and retry latencies characteristic of external agent supervisors.

### A Worked Example
Consider a coding agent resolving an issue in the Django repository:
1. **Unsteered Failure**: At step 25, the agent locates the buggy queryset method. In steps 26–30 (overthinking), the agent enters circular internal monologues, repeatedly analyzing the same variable assignments without executing a reproducer script. Alternatively, in step 31 (overacting), it repeatedly runs `pytest tests/test_query.py` without applying code modifications, rapidly consuming its max-step budget.
2. **Hook Detection**: At step 26, upon generating `</think>`, the residual stream hook projects the hidden state onto $\hat{\mathbf{v}}_{\text{OT}}$, registering a projection of $3.2 \sigma_{\text{CAL}}$, which significantly exceeds the band threshold $\tau = 2.0 \sigma_{\text{CAL}}$.
3. **Dynamic Steering**: TACT-Gate immediately subtracts the excess projection scaled by $\lambda=0.5$. Relieved of the overthinking activation bias, the model ceases repetitive contemplation and immediately executes a concrete file edit, converting an otherwise failing trajectory into an efficient 12-step resolution.

## Key Experimental Results

### Main Results
TACT was evaluated across open-weight reasoning models—Qwen3.5-27B (dense) and Gemma-4-26B-A4B-it (sparse MoE)—on three benchmarks: SWE-bench Verified (SWE-V), Terminal-Bench 2.0 (TB2), and CLAW-Eval (CLAW, evaluated via Pass@3). Baselines include prompt reminders (Reminder, ReCAP) and reflective re-planning (AgentReflect, AgentDebug).

| Model | Method | SWE-V Res. (%) ↑ | SWE-V Steps ↓ | TB2 Res. (%) ↑ | TB2 Steps ↓ | CLAW Pass@3 (%) ↑ | CLAW Steps ↓ | Avg. Res. (%) ↑ |
|---|---|---|---|---|---|---|---|---|
| **Qwen3.5-27B** | Base Model | 67.0 | 75.2 | 30.3 | 48.2 | 55.9 | 12.3 | 51.1 |
| | Reminder | 66.2 | 78.0 | 29.8 | 50.4 | 55.5 | 12.7 | 50.5 |
| | ReCAP | 67.9 | 75.8 | 31.1 | 49.5 | 56.4 | 12.5 | 51.8 |
| | AgentReflect | 68.4 | 73.1 | 32.0 | 46.8 | 57.0 | 11.9 | 52.5 |
| | AgentDebug† | 70.5 | 116.4 | 32.8 | 81.7 | 58.2 | 16.9 | 53.8 |
| | **TACT-Cap (Ours)** | 69.1 | **55.7** | 32.6 | **36.5** | 57.8 | **9.4** | 53.2 |
| | **TACT-Add (Ours)** | 73.0 | 67.5 | 35.9 | 42.7 | 61.2 | 11.1 | 56.7 |
| | **TACT-Gate (Ours)** | **73.3** | 65.3 | **36.0** | 41.2 | **61.5** | 10.8 | **56.9** |
| **Gemma-4-26B-A4B-it** | Base Model | 59.7 | 52.1 | 15.7 | 18.2 | 56.3 | 9.2 | 43.9 |
| | Reminder | 60.0 | 53.2 | 15.9 | 18.6 | 56.8 | 9.3 | 44.2 |
| | ReCAP | 61.0 | 52.5 | 16.7 | 18.4 | 57.6 | 9.1 | 45.1 |
| | AgentReflect | 60.4 | 51.0 | 16.0 | 17.7 | 56.9 | 9.0 | 44.4 |
| | AgentDebug† | 62.0 | 78.9 | 17.2 | 31.5 | 58.0 | 12.6 | 45.7 |
| | **TACT-Cap (Ours)** | 61.6 | **38.6** | 17.0 | **13.9** | 58.2 | **7.0** | 45.6 |
| | **TACT-Add (Ours)** | 65.2 | 46.2 | 18.9 | 16.5 | 61.0 | 8.4 | 48.4 |
| | **TACT-Gate (Ours)** | **65.5** | 44.7 | **19.1** | 16.0 | **61.4** | 8.1 | **48.7** |

*(Note: † AgentDebug requires at least two rollouts per task upon initial failure, inflating execution steps by 1.4×–1.7×; all TACT variants operate in a single rollout)*

### Ablation Study
Ablation of components on SWE-bench Verified using Qwen3.5-27B under TACT-Gate ($\lambda=0.5$):

| Variant | OT Axis | OA Axis | Orthog | Layers | Resolve (%) ↑ | Δ | Steps ↓ |
|---|---|---|---|---|---|---|---|
| **Baseline (no steering)** | – | – | – | – | 67.0 | – | 75.2 |
| **Full method (TACT-Gate)** | ✓ | ✓ | ✓ | top-10 | **73.3** | **+6.3** | **65.3** |
| w/o OT axis (OA only) | – | ✓ | – | top-10 | 69.6 | +2.6 | 71.5 |
| w/o OA axis (OT only) | ✓ | – | – | top-10 | 71.2 | +4.2 | 69.7 |
| w/o orthogonalization | ✓ | ✓ | – | top-10 | 70.5 | +3.5 | 70.0 |
| w/o layer selection (all 64) | ✓ | ✓ | ✓ | all 64 | 68.4 | +1.4 | 73.9 |

### Key Findings
- **Dual-axis Orthogonalization Prevents Cross-Interference**: Steering along only the OT axis yields a +4.2 pp gain, while steering along the OA axis yields +2.6 pp. Applying dual axes without Gram-Schmidt yields only +3.5 pp due to non-orthogonal interference in activation space; orthogonalization unlocks the full +6.3 pp boost (+2.8 pp over the unorthogonalized dual setup).
- **Drift Concentrates in Early-to-Middle Layers**: AUC analysis demonstrates that OT-vs-CAL separation peaks at layer 3 (AUC = 0.91) and remains above 0.86 through layer 20, before dropping below 0.70 in deeper layers. Steering the top-10 layers significantly outperforms steering all 64 layers (73.3% vs 68.4%), avoiding late-layer representational noise.
- **Selective Capping Maximizes Step Efficiency**: While TACT-Gate achieves the highest resolve rate (+5.8 pp average), TACT-Cap provides the largest step reduction, cutting steps-to-resolve by 26% on SWE-bench Verified (75.2 down to 55.7 steps) with zero prompt modifications.
- **Robustness Across LLM Judges**: Re-extracting drift axes using Claude Opus 4.6 instead of GPT-5.4 results in less than 1.0 pp variance on SWE-bench Verified resolve rate (72.7% vs 73.3%), proving that the geometric failure directions reflect fundamental model states rather than judge-specific labeling artifacts.

## Highlights & Insights
- **Geometric Grounding of Long-Horizon Decision Failures**: Rather than attributing multi-step agent breakdown to vague "context fatigue," TACT demonstrates that overthinking and overacting are linearly encoded at the boundary `</think>` token in residual streams, exhibiting high linear separability (AUC $\approx 0.90$).
- **Zero-Token, Constant-Time Test-Time Intervention**: Unlike external reflection loops or prompt engineering, TACT operates as a constant-time in-flight hook on the residual stream, saving up to 26% execution steps without consuming additional API tokens, context window space, or multi-attempt rollouts.
- **Cross-Architecture Generalization**: Consistent gains across dense (Qwen3.5) and sparse MoE (Gemma-4) reasoning architectures confirm that think-act allocation geometry is a fundamental property of transformer-based reasoning agents.

## Limitations & Future Work
- **White-Box Model Constraint**: TACT requires direct access to model residual streams and forward hook registration, limiting its immediate deployment to open-weight models and precluding black-box API services.
- **Domain-Specific Trajectory Grounding**: The current drift axes are extracted from software engineering and terminal interaction traces; cross-domain generalization to non-coding agents (e.g., open web navigation or creative writing) requires further empirical validation.
- **Feature Granularity**: The current framework employs dense linear contrastive vectors; decomposing drift directions using sparse autoencoders (SAEs) into monosemantic circuits represents a promising direction for more granular control.

## Related Work & Insights
- **vs Reflexion / AgentDebug (External Behavioral Feedback)**: External feedback mechanisms treat models as black boxes, correcting drift only after erroneous reasoning or commands contaminate the prompt context, incurring 1.4×–1.7× step penalties. TACT intervenes internally prior to token emission, enhancing accuracy while cutting trajectory lengths.
- **vs Representation Engineering / ITI (Inference-Time Interventions)**: Prior representation engineering primarily targets single-turn static properties like honesty, refusal, or persona. TACT extends activation steering to complex, multi-turn dynamic planning, capturing context-dependent think-act trade-offs over hundreds of agent steps.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering application of internal residual stream activation steering to resolve long-horizon think-act allocation failures in autonomous coding agents.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across dense and MoE architectures, three standard benchmarks, layer-wise AUC sweeps, and cross-judge audits.
- Writing Quality: ⭐⭐⭐⭐⭐ Precise mathematical formulations, compelling geometric intuitions, clean visualizations, and rigorous empirical validation.
- Value: ⭐⭐⭐⭐⭐ Establishes a highly efficient, training-free paradigm for enhancing reliability and reducing compute waste in autonomous coding agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Sandboxed Coding Agents are Competitive Omni-modal Task Solvers](https://en.papernotes.org/NeurIPS2026/code_intelligence/sandboxed_coding_agents_are_competitive_omni-modal_task_solvers/)
- [\[NeurIPS 2026\] SWE Atlas: Benchmarking Coding Agents Beyond Issue Resolution](swe_atlas_benchmarking_coding_agents_beyond_issue_resolution.md)
- [\[NeurIPS 2026\] MOSAIC-Bench: Measuring Compositional Vulnerability Induction in Coding Agents](mosaic-bench_measuring_compositional_vulnerability_induction_in_coding_agents.md)
- [\[NeurIPS 2026\] Frontier Coding Agents Use Metaprogramming to Adapt to Unfamiliar Programming Languages](https://en.papernotes.org/NeurIPS2026/code_intelligence/frontier_coding_agents_use_metaprogramming_to_adapt_to_unfamiliar_programming_la/)
- [\[NeurIPS 2026\] SWE-Chain: Benchmarking Coding Agents on Chained Release-Level Package Upgrades](swe-chain_benchmarking_coding_agents_on_chained_release-level_package_upgrades.md)

</div>

<!-- RELATED:END -->

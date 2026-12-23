---
title: >-
  [Paper Note] WorldCoder-Bench: Benchmarking Physically Grounded 3D World Synthesis
description: >-
  [NeurIPS 2026][Code Intelligence][3D World Synthesis] A benchmark of 2,026 tasks evaluating physically grounded Three.js world synthesis with StateProbe execution verification under hidden mutation-hardened contracts.
tags:
  - NeurIPS 2026
  - "Code Intelligence"
  - 3D World Synthesis
  - Code Generation
  - Physical Grounding
date: 2026-10-30
content_hash: 58a9134bc293d04e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/code_intelligence/worldcoder-bench_benchmarking_physically_grounded_3d_world_synthesis/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/code_intelligence/worldcoder-bench_benchmarking_physically_grounded_3d_world_synthesis/) for clean math rendering, diagrams, and cross-venue search.

# WorldCoder-Bench: Benchmarking Physically Grounded 3D World Synthesis

**Conference**: NeurIPS 2026  
**arXiv**: [2606.01869](https://arxiv.org/abs/2606.01869)  
**Code**: [https://anonymous.4open.science/r/WorldCoder-Bench/](https://anonymous.4open.science/r/WorldCoder-Bench/)  
**Area**: Code Intelligence  
**Keywords**: 3D world synthesis, physical grounding, Three.js code generation, execution verification, hidden behavioral contracts  
**Web**: [https://en.papernotes.org/NeurIPS2026/code_intelligence/worldcoder-bench_benchmarking_physically_grounded_3d_world_synthesis/](https://en.papernotes.org/NeurIPS2026/code_intelligence/worldcoder-bench_benchmarking_physically_grounded_3d_world_synthesis/)  

## TL;DR
Introduces WorldCoder-Bench, the first benchmark for executable and physically grounded browser-native 3D world synthesis comprising 2,026 expert-curated Three.js tasks, and proposes StateProbe, an execution-based verification protocol with mutation-hardened behavioral contracts revealing frontier LLMs' critical shortcomings in dynamic transitions and state synchronization.

## Background & Motivation
Frontier large language models (LLMs) are transitioning from generating static UI layouts to producing executable, end-to-end interactive web applications. Synthesizing interactive 3D physics simulators, scientific visualizations, configurable product showcases, and casual games from natural language using browser-native technologies—specifically WebGL via Three.js—presents a transformative paradigm for 3D content creation. However, when the deliverable evolves from a standard webpage into a complete interactive 3D world, visual plausibility ceases to serve as a reliable proxy for behavioral correctness: objects must collide at precise coordinates, energy must dissipate or be conserved under physical laws, and UI controls must remain tightly synchronized with internal physics engine states during ongoing user interactions.

Existing web and multimodal code generation benchmarks suffer from a fundamental blind spot. Whether employing DOM tree parsing, screenshot visual matching, or multimodal LLM visual judges, prior methods only observe superficial rendering artifacts from the outside. In Three.js applications, the entire 3D scene unfolds inside an opaque `<canvas>` element where 3D meshes, velocities, collision detections, and event chains remain sealed within the JavaScript runtime. Experiments demonstrate that DOM inspection exhibits virtually zero correlation with internal state correctness (per-pair Kendall rank correlation $\tau_b = -0.021$). Furthermore, an 8-turn visual inspection agent—operating at roughly $400\times$ the computational cost of DOM parsing—still grants passing marks to 45.6% of severely defective programs. Surface heuristics are not merely noisy; they fundamentally misdirect the optimization of 3D coding models.

To pierce through the canvas boundary and verify the internal mechanics of generated 3D worlds, this work develops an execution-based state verification framework. **Core idea: curate WorldCoder-Bench spanning 2,026 interactive tasks across simulation, rendering, and application intents, and couple it with StateProbe—an execution verification protocol leveraging sandboxed Chromium, hidden behavioral contracts, and mutation testing to rigorously measure physical grounding and state consistency.**

## Method

### Overall Architecture
WorldCoder-Bench models 3D world synthesis as an end-to-end conditional code generation problem. The input comprises a natural language brief, a required runtime interface schema, and optional `.glb` assets. The model must produce a single, self-contained HTML page embedding Three.js logic that renders the scene and exposes a standardized runtime state interface (such as `window.__3D_STATE__`). StateProbe executes the generated program in a headless Chromium sandbox managed via Playwright, executes scripted action sequences (mouse clicks, dragging, keyboard inputs, and physics step commands), snapshots runtime states before and after each action, evaluates state transitions against hidden behavioral contracts via numerical assertions, and computes hierarchical coverage and economic utility metrics.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Specification<br/>Natural language brief + state schema + .glb assets"] --> B["End-to-End Three.js World Synthesis<br/>Zero-shot generation of a self-contained HTML page"]
    B --> C["Sandboxed Headless Browser Execution<br/>Playwright-managed Chromium loading WebGL context"]
    C --> D["Action-Driven State Probing<br/>Scripted action sequences capturing pre/post-action snapshots"]
    D --> E["Mutation-Hardened Hidden Contract Verification<br/>Numerical assertions and physical invariant checks on state deltas"]
    E --> F["Evaluation Reporting<br/>Diagnostic coverages (A/S/T/V-Cov) + economic multipliers (RoA/TEM)"]
```

### Key Designs

**1. Macro-Category and Difficulty-Stratified Task Curation: Covering Simulation, Rendering, and Application Needs**
Prior web coding benchmarks focus narrowly on static layout or basic widgets, overlooking the functional breadth required for 3D web environments. WorldCoder-Bench partitions tasks into three macro-categories according to primary user intent: observing dynamical physical evolution (Simulation, 649 tasks), controlling visual presentation and shaders (Rendering, 620 tasks), and completing goal-driven interactive workflows (Application, 757 tasks), spanning 15 fine-grained domains. Hand-crafted by five graphics PhD researchers, expanded via LLM pipelines, and filtered through deterministic runtime checks, the benchmark yields 2,026 canonical tasks. The primary evaluation split, WorldCoder-Core, isolates 205 challenging tasks (80% at difficulty levels D5–D6). Additionally, WorldCoder-Robust introduces 615 variants by perturbing physical constants (gravity, elasticity, mass), initial configurations, and object counts to prevent models from memorizing static prompt templates.

**2. Mutation Testing Calibration for Hidden Behavioral Contracts: Preventing Permissive Evaluations**
Hand-crafted test assertions often suffer from overly loose tolerances or overlooked logical failure modes. StateProbe equips each task with an executable hidden specification defining expected interactive affordances, reachable world states, post-action transition invariants, and physical conservation laws. Crucially, the evaluator incorporates mutation testing from software engineering: systematic programmatic defects—such as stale state updates, modified physical constants, broken asset loading, swapped event listeners, and mismatched HUD displays—are injected into baseline solutions. A behavioral contract is admitted into StateProbe only if it successfully detects and rejects 100% of these mutated variants, ensuring that a `Check_Pass` reflects genuine mechanical correctness rather than lax assertion thresholds.

**3. Action-Driven State Snapshot Probing: Piercing the Canvas to Verify Internal State Dynamics**
Because internal WebGL states cannot be reconstructed from external pixels, StateProbe mandates that generated code exposes a standard global object `window.__3D_STATE__` that surfaces coordinates, linear/angular velocities, camera poses, active modes, counters, and interaction flags. Within a Playwright-controlled Chromium instance, StateProbe first screens for execution stability, filtering out scripts with early JavaScript syntax errors or WebGL context failures (`Runtime_Crash`). For stable programs, StateProbe executes deterministic interaction sequences, capturing state snapshots before and after each action to evaluate the delta $\Delta s = s_{\text{after}} - s_{\text{before}}$, directly verifying floating-point physical energy conservation, collision responses, and UI-to-engine synchronization.

**4. Quality-Discounted Economic Utility Multipliers: Quantifying Real Automation Value**
Raw accuracy rates fail to capture industrial development value, and hallucinated code from inexpensive models can incur substantial debugging overhead. The benchmark introduces Return on Automation (RoA) and Time Efficiency Multiplier (TEM). Anchored to an average 3D web developer hourly wage $R = \$60/\text{hour}$ and expert-annotated human completion hours $H_{\text{human}}(t)$, the metrics incorporate normalized Verification Coverage $\widehat{\text{V-Cov}}(t) \in [0, 1]$ as an explicit quality discount factor:
$$\text{RoA} = \frac{\sum_{t=1}^{n}\widehat{\text{V-Cov}}(t)\cdot H_{\text{human}}(t)\cdot R}{\sum_{t=1}^{n}C_{\text{model}}(t)}, \quad \text{TEM} = \frac{\sum_{t=1}^{n}\widehat{\text{V-Cov}}(t)\cdot H_{\text{human}}(t)}{\sum_{t=1}^{n}H_{\text{model}}(t)}$$
Generated programs only accrue positive economic value and human labor savings in proportion to passing behavioral assertions; failed or non-functional outputs are penalized and earn zero credit.

## Key Experimental Results

### Main Results
Nine frontier commercial and open-weights LLMs were evaluated zero-shot on WorldCoder-Core (205 challenging tasks), reporting Verification Coverage (V-Cov), macro-category scores, diagnostic coverages (Affordance A-Cov, State S-Cov, Transition T-Cov), and economic utility metrics.

| Model | V-Cov (%) ↑ | Sim. (%) | Render. (%) | App. (%) | A-Cov (%) | S-Cov (%) | T-Cov (%) | RoA ($/$) ↑ | TEM (hr/hr) ↑ |
|---|---|---|---|---|---|---|---|---|---|
| **GPT-5.4** | **27.8** | 26.8 | **37.8** | **23.5** | 66.2 | **46.1** | **26.3** | 1,264.6 | **68.87** |
| **Gemini 3.1 Pro Preview** | 26.5 | **27.0** | 35.9 | 21.4 | **67.4** | 45.9 | 25.1 | 1,551.2 | 56.81 |
| **Qwen3.6-Plus** | 25.3 | 24.6 | 30.4 | 23.2 | 65.3 | 43.6 | 23.7 | 4,343.9 | 37.10 |
| **MiniMax-M2.7** | 23.0 | 22.6 | 30.2 | 19.7 | 57.6 | 39.9 | 21.7 | 12,322.2 | 48.36 |
| **DeepSeek-V3.2** | 21.9 | 21.3 | 28.8 | 18.8 | 60.5 | 37.4 | 20.7 | 14,538.8 | 22.49 |
| **Claude Sonnet 4.6** | 18.7 | 21.4 | 25.1 | 13.7 | 56.5 | 33.4 | 17.0 | 1,020.7 | 48.34 |
| **Kimi-K2.5** | 18.2 | 13.6 | 29.3 | 15.8 | 50.9 | 34.4 | 17.1 | 4,062.7 | 38.26 |
| **Claude Opus 4.6** | 17.5 | 18.2 | 22.2 | 14.6 | 58.6 | 38.3 | 15.8 | 562.3 | 44.19 |
| **DeepSeek-V4-Flash** | 16.5 | 11.8 | 24.2 | 15.8 | 40.6 | 30.7 | 15.9 | **19,150.4** | 23.23 |

### Ablation Study: External Paradigm Comparison & Parameter Robustness
The authors systematically evaluated the alignment between external evaluation paradigms and true state verification (V-Cov), alongside robustness under randomized physical parameters on WorldCoder-Robust.

| Paradigm (WorldCoder-Core) | Pass Rate (%) | Kendall $\tau_b$ vs. V-Cov | FPR (%) ↓ | Relative Cost |
|---|---|---|---|---|
| DOM-only inspection | 32.6 | -0.021 | 33.7 | 1.0× |
| Screenshot + VLM Judge (GPT-5.4) | 2.7 | -0.068 | 3.2 | ~50× |
| Pure Agent (8-step inspection) | 49.7 | +0.111 | 45.6 | ~400× |
| **StateProbe (Ours, V-Cov Ground Truth)** | — | **1.000** | **0.0** | ~2× |

| Model (WorldCoder-Robust) | V-Cov (%) ↑ | A-Cov (%) | S-Cov (%) | T-Cov (%) | Relative Drop vs. Core |
|---|---|---|---|---|---|
| **GPT-5.4** | **19.9** | 65.6 | 44.9 | **18.3** | -7.9% |
| **Gemini 3.1 Pro** | 19.1 | **66.8** | **46.3** | 17.6 | -7.4% |
| **Kimi-K2.5** | 15.6 | 57.9 | 34.9 | 14.3 | -2.6% |
| **Claude Opus 4.6** | 13.9 | 58.3 | 39.8 | 12.4 | -3.6% |
| **Qwen3.6-Plus** | 13.5 | 52.2 | 34.8 | 12.1 | -11.8% |

### Key Findings
- **Behavioral Correctness Remains Unsolved**: The top-performing system (GPT-5.4) attains only 27.8% V-Cov, with no evaluated model reaching 30%. Open-weights model Qwen3.6-Plus (25.3%) trails the proprietary leader by only 2.5 points.
- **The Presence-vs-Behavior Gap**: Diagnostic layers demonstrate a steep pyramidal drop. Models reliably instantiate scene assets and interactive widgets (A-Cov 40.6%–67.4%) and reach static intermediate states (S-Cov 30.7%–46.1%), but action-driven state transitions experience severe collapse (T-Cov 15.8%–26.3%).
- **Failure of External Evaluation Paradigms**: DOM inspection is completely uncorrelated with runtime correctness ($\tau_b = -0.021$). Screenshot-based VLM judges penalize surface visual variations indiscriminately ($\tau_b = -0.068$). Even an 8-step autonomous inspection agent incurs an unacceptable false positive rate of 45.6%, approving heavily defective outputs despite costing $400\times$ more than DOM checks.
- **Perturbations Expose Template Memorization**: When physical parameters and asset names are perturbed in WorldCoder-Robust, Qwen3.6-Plus suffers a steep drop of 11.8 percentage points (falling from 25.3% to 13.5%), highlighting reliance on memorized templates. GPT-5.4 and Gemini 3.1 Pro maintain superior mechanism-level generalization.
- **Failures Dominated by Drift and Broken Chains**: Fine-grained categorization of zero-T-Cov samples reveals that State Schema Drift (42.8%) and Broken Interaction Chains (40.8%) account for 83.6% of failures, indicating that models struggle to maintain and mutate internal state structures consistently upon receiving user events.

## Highlights & Insights
- **StateProbe Pierces the WebGL Canvas**: By requiring standardized state exports verified via action-delta snapshots in headless Chromium, StateProbe provides deterministic, fine-grained state evaluation at only twice the cost of DOM checks.
- **Mutation-Hardened Evaluation Rigor**: Adopting mutation testing to calibrate contracts guarantees that hidden assertions detect synthetically injected faults, preventing metric inflation from lax thresholds.
- **Quality-Discounted Economic Utility Framework**: By incorporating developer labor rates, generation latency, and token costs with quality discounts, RoA and TEM reveal practical deployment strategies: highly efficient models like DeepSeek-V4-Flash maximize RoA ($19,150/$) for budget-constrained tasks, while GPT-5.4 provides top TEM (68.87 hr/hr) for latency-critical settings.

## Limitations & Future Work
- **Strict Interface Compliance Burden**: Requiring models to adhere strictly to the `window.__3D_STATE__` schema causes 42.8% of errors to stem from naming discrepancies or missing properties, partially confounding pure spatial reasoning with instruction-following precision.
- **Near-Zero Utility on Long-Tail Complexity**: In intricate physical simulations and open-ended creative graphics, model utility collapses to near-zero, demonstrating that current zero-shot generation cannot reliably handle complex multi-step numerical integration.
- **Absence of Agentic Self-Repair Loops**: The benchmark currently focuses on single-turn generation; future work should explore closed-loop multi-turn agents that leverage StateProbe assertion errors for iterative code debugging.

## Related Work & Insights
- **vs Design2Code / WebUIBench**: Prior benchmarks focus on static 2D layout and HTML/CSS structure using pixel or DOM comparisons; WorldCoder-Bench targets 3D WebGL environments requiring physical invariants, coordinate transformations, and hidden runtime state synchronization.
- **vs GameDevBench / V-GameGym**: Game development benchmarks rely on complex desktop engines (Godot 4) or 2D Pygame scripts; this work focuses on lightweight, browser-native Three.js stacks using headless browser state probing.
- **vs 3D Visual Benchmarks (GT23D-Bench / RelScene)**: Visual 3D benchmarks evaluate surface geometric completeness and rendering fidelity; WorldCoder-Bench evaluates executable programmatic behavior, physical dynamics, and interactive controllability.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering execution-based state probing and mutation-hardened contract verification for browser-native 3D code generation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive study across 9 frontier LLMs, 2,026 tasks, external paradigm ablations, and economic utility analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear exposition, rigorous task formulation, and insightful diagnostic breakdowns.
- Value: ⭐⭐⭐⭐⭐ Establishes an essential benchmark bridging generative AI and physically grounded, interactive 3D virtual environments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Project Auto-World: Towards Automated Benchmarking of Neural Relational Reasoners](https://en.papernotes.org/NeurIPS2026/llm_evaluation/project_auto_world_towards_automated_benchmarking_of_neural_relational/)
- [\[NeurIPS 2026\] Workspace-Bench 1.0: Benchmarking AI Agents on Workspace Tasks with Large-Scale File Dependencies](../llm_agent/workspace-bench_10_benchmarking_ai_agents_on_workspace_tasks_with_large-scale_fi.md)
- [\[NeurIPS 2026\] ProCARE: Real-World Study Automation via Profile-Grounded Evidence Contracts](https://en.papernotes.org/NeurIPS2026/llm_agent/procare_real-world_study_automation_via_profile-grounded_evidence_contracts/)
- [\[NeurIPS 2026\] SOL-ExecBench: Speed-of-Light Benchmarking for Real-World GPU Kernels Against Hardware Limits](sol-execbench_speed-of-light_benchmarking_for_real-world_gpu_kernels_against_har.md)
- [\[CVPR 2026\] WiTTA-Bench: Benchmarking Test-Time Adaptation for WiFi Sensing](../../CVPR2026/others/witta-bench_benchmarking_test-time_adaptation_for_wifi_sensing.md)

</div>

<!-- RELATED:END -->

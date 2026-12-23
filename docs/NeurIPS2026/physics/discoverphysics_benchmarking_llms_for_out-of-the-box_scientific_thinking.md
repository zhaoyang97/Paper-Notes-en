---
title: >-
  [Paper Note] DiscoverPhysics: Benchmarking LLMs for Out-of-the-Box Scientific Thinking
description: >-
  [NeurIPS 2026][Physics & Scientific Computing][scientific discovery benchmark] DiscoverPhysics introduces an interactive scientific discovery benchmark spanning 22 simulated worlds with non-canonical physics laws, evaluating LLM agents on both held-out trajectory prediction MSE and expert-rubric conceptual explanations through multi-round active experimentation.
tags:
  - "NeurIPS 2026"
  - "Physics & Scientific Computing"
  - "scientific discovery benchmark"
  - "LLM evaluation"
  - "interactive experimentation"
  - "non-canonical physics"
  - "hypothesis refinement"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/physics/discoverphysics_benchmarking_llms_for_out-of-the-box_scientific_thinking/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/physics/discoverphysics_benchmarking_llms_for_out-of-the-box_scientific_thinking/) for clean math rendering, diagrams, and cross-venue search.

# DiscoverPhysics: Benchmarking LLMs for Out-of-the-Box Scientific Thinking

**Conference**: NeurIPS 2026  
**arXiv**: [2605.26087](https://arxiv.org/abs/2605.26087)  
**Area**: Physics & Scientific Computing  
**Keywords**: scientific discovery benchmark, LLM evaluation, interactive experimentation, non-canonical physics, hypothesis refinement  
**Web**: [https://en.papernotes.org/NeurIPS2026/physics/discoverphysics_benchmarking_llms_for_out-of-the-box_scientific_thinking/](https://en.papernotes.org/NeurIPS2026/physics/discoverphysics_benchmarking_llms_for_out-of-the-box_scientific_thinking/)  

## TL;DR
DiscoverPhysics introduces an interactive scientific discovery benchmark spanning 22 simulated worlds with non-canonical physics laws, evaluating LLM agents on both held-out trajectory prediction MSE and expert-rubric conceptual explanations through multi-round active experimentation.

## Background & Motivation
Frontier large language models demonstrate graduate-level proficiency on standardized physics evaluations like GPQA and symbolic regression tasks over textbook equations. However, these static evaluations conflate genuine scientific reasoning with the rote recall of established human science. Existing interactive physics discovery benchmarks (e.g., NewtonBench, PhysGym) typically shift parameters within canonical force laws or explicitly reveal named variables, reducing the scientific enterprise to numerical curve fitting within known functional families rather than evaluating open-ended hypothesis generation.

The core tension of scientific discovery is that empirical predictive accuracy decouples from explanatory understanding. Throughout the history of natural science, observational models frequently fitted empirical data long before the underlying generative principles were identified—from empirical Lorentz transformations preceding Einstein's light-speed invariance, to early mechanical conservation laws preceding Noether's symmetry theorem. In machine learning evaluations, optimizing solely for trajectory mean squared error (MSE) rewards flexible surface interpolators that fit local data while failing to grasp the underlying physical mechanism, missing the conceptual explanations that enable true out-of-distribution generalization.

This paper addresses this gap by removing the anchor of real-world physics memory, placing models into simulated black-box worlds governed by deliberately non-canonical interaction laws. **Core idea: establish DiscoverPhysics, an interactive simulation benchmark of 22 worlds featuring non-standard physics (exponential screening, fractional Laplacians, hidden particle species, and anisotropic drifting ether), requiring LLM agents to actively design probe experiments and iteratively refine hypotheses under a decoupled dual evaluation of trajectory MSE and expert-rubric conceptual explanation score.**

## Method

### Overall Architecture
The DiscoverPhysics benchmark evaluates scientific discovery as an active, closed-loop interactive process. Each world's dynamics are governed by hidden differential equations of motion computed dynamically on demand by an $N$-body simulator, preventing static dataset contamination. Over an experimental round budget (up to 16 rounds), an agent designs probe configurations, receives noisy particle trajectory feedback, queries an optional least-squares fitting tool, and ultimately submits a natural-language physical explanation alongside an executable Python simulator function.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Black-box World Definition<br/>hidden non-canonical force laws"] --> B["Probe Experimentation Design<br/>submit initial states & sample times"]
    B --> C["Symplectic N-body Simulator<br/>integrate trajectories under observation noise"]
    C --> D["Least-Squares Parameter Fitting<br/>calibrate proposed candidate law parameters"]
    D --> E["Dual Evaluation Suite<br/>held-out trajectory MSE & rubric explanation score"]
```

### Key Designs

**1. Non-Canonical Physical Worlds and Multi-Species Couplings: Eliminating Pretraining Memorization**

To ensure models cannot rely on memorized scientific literature, the benchmark curates 22 simulated worlds (11 public, 11 private held-out). Particles carry generalized kinematic charges $\mathbf{q}_i \equiv (s_i, c_i)$, separating a source charge $s_i$ (field generation strength) from a response charge/inertia $c_i$ (susceptibility to external fields). Pairwise interactions follow the generalized form:
$$
\mathbf{F}_{i \leftarrow j} = F_{\mathrm{mag}}\left(r_{ij}, \mathbf{q}_i, \mathbf{q}_j, t\right) \hat{\mathbf{r}}_{ij}
$$
The suite covers diverse non-standard phenomena: (1) **Yukawa screened gravity** with characteristic screening length $\lambda$ producing $e^{-r/\lambda}$ suppression; (2) **Fractional Laplacian gravitation** governed by $-(-\nabla^2)^\alpha$; (3) **Hidden species and dark matter**, where unseen sources distort visible orbits or multiple particle classes possess distinct coupling signs; (4) **Anisotropic ether and Hubble expansion**, introducing uniform directional drift or position-dependent radial expansion; and (5) **Time-modulated oscillator couplings**, where the gravitational constant reverses sign sinusoidally ($G(t) = G_0 \cos(\omega t + \varphi)$). Agents must deduce the functional operator rather than fine-tune Newtonian constants.

**2. Active Closed-Loop Experimentation: Assessing Long-Horizon Scientific Inquiry**

Rather than passively processing a static dataset, the agent acts as an experimentalist. In each round, the model outputs a structured JSON specification containing test probe initial positions $\mathbf{r}(0)$, velocities $\mathbf{v}(0)$, mass/charge couplings, and measurement timestamps. The simulator numerically evolves the system using high-order integrators (defaulting to the 4th-order symplectic Yoshida4 integrator) and injects Gaussian observation noise (default $\sigma = 0.05$). To rigorously isolate experimental design ability from retrospective reasoning, the benchmark provides a **Randomized Mode** ablation where probe initial conditions are sampled uniformly at random across rounds, directly exposing whether an agent's targeted interventions provide informational gain over passive data consumption.

**3. Dual-Axis Evaluation: Decoupling Trajectory Predictive Accuracy and Conceptual Explanation**

Recognizing that accurate curve fitting does not imply scientific understanding, DiscoverPhysics scores models across two independent axes:
- **Normalized Trajectory MSE**: The submitted Python function is calibrated using least-squares optimization over up to 5 declared free parameters on the agent's observed data. It is then evaluated on noise-free **held-out test particles** never seen during experimentation. The resulting Euclidean trajectory MSE is normalized by the variance of the test particle trajectories to ensure comparability across disparate worlds.
- **Rubric-Guided Explanation Score**: An independent frontier LLM judge (Claude-Opus-4.6, held out from the benchmarked models) grades the agent's natural-language conceptual explanation against human-expert rubrics on a 0–10 scale. Full marks require accurately identifying the governing differential operator, potential structure, charge-inertia relationships, and characteristic scales.
- **World Pass Criterion (pass@k)**: An attempt passes a world if and only if its normalized trajectory MSE is $\le 0.10$ (under 10% relative error) and its explanation score is $\ge 0.90$ (raw score $\ge 9.0/10$). Pass rates across $k$ attempts (pass@$k$) are calculated via bootstrap resampling across random seeds.

### A Worked Example: Contrasting Exploration Trajectories on the Oscillator World
In the Oscillator World ($G(t) = G_0 \cos(\omega t + \varphi)$):
- **Successful Discovery (Claude-Opus-4.7, Passed in Round 4)**: In Round 1, the agent runs a broad spatial probe sweep and observes anomalous velocity reversals over time. In Round 2, it hypothesizes an explicit time-dependent force and designs long-duration measurement intervals spanning tens of seconds to measure the oscillation frequency $\omega$ and phase $\varphi$. In Round 3, it submits a cosine-modulated central force to the parameter-fitting tool. In Round 4, after verifying convergence of the fit, it commits the correct time-dependent law, achieving low MSE and an explanation score of 1.0.
- **Premature Convergence Failure (Identical Model, Different Seed)**: In Round 1, the agent observes probe dynamics exclusively over very short durations ($t \ll 1/\omega$). It immediately anchors on a static $1/r$ force law. In subsequent rounds, it continues probing extremely short timescales where time-dependent modulation is masked by observational noise. When parameter fits yield poor residuals, it attributes them to noise rather than questioning its static hypothesis, submitting an incorrect static power-law with an explanation score of 0.

## Key Experimental Results

### Main Results
Benchmark results across 11 frontier proprietary and open-source models on all 22 physical worlds (5 seeds per model, 5% observation noise):

| Model | Architecture Type | Mean Explanation (0–1) | Normalized MSE | pass@1 (%) | pass@3 (%) | pass@5 (%) |
|-------|-------------------|------------------------|----------------|------------|------------|------------|
| **Claude-Opus-4.7** | Proprietary | **0.61 ± 0.03** | 0.010 | **26.4 ± 0.3** | **43.1 ± 0.2** | **50.0** |
| **GPT-5.5** | Proprietary | 0.59 ± 0.03 | **0.002** | 21.7 ± 0.2 | 30.8 ± 0.1 | 36.4 |
| Qwen3.5-397B-A17B | Open-weight | 0.33 ± 0.03 | 0.100 | 4.5 ± 0.1 | 8.6 ± 0.01 | 9.1 |
| GPT-5.4 | Proprietary | 0.29 ± 0.03 | 6.700 | 0.9 ± 0.1 | 2.7 ± 0.1 | 4.5 |
| Claude-Sonnet-4.6 | Proprietary | 0.28 ± 0.02 | 2.800 | 1.8 ± 0.1 | 5.5 ± 0.1 | 9.1 |
| Kimi-K2.5 | Open-weight | 0.29 ± 0.02 | 0.800 | 2.6 ± 0.1 | 6.8 ± 0.1 | 9.1 |
| Qwen3-235B-A22B | Open-weight | 0.24 ± 0.02 | 1.000 | 1.0 ± 0.1 | 2.7 ± 0.1 | 4.5 |
| Claude-Haiku-4.5 | Proprietary | 0.23 ± 0.02 | 3.100 | 0.0 | 0.0 | 0.0 |
| GPT-OSS-120B | Open-weight | 0.22 ± 0.02 | 1.600 | 0.0 | 0.0 | 0.0 |
| GPT-OSS-20B | Open-weight | 0.14 ± 0.02 | 0.700 | 0.0 | 0.0 | 0.0 |
| LLaMA-3.3-70B | Open-weight | 0.10 ± 0.01 | 14.100 | 0.0 | 0.0 | 0.0 |

### Ablation Study: Impact of Experimental Rounds and Active Design
Evaluating top models across experimentation budgets (2, 4, 8, 16 rounds) and comparing active guided experiments against uniform random probes:

| Experimental Rounds & Strategy | GPT-5.5 Expl. Score | GPT-5.5 Norm. MSE | Opus-4.7 Expl. Score | Opus-4.7 Norm. MSE | Behavioral Characteristics |
|--------------------------------|---------------------|-------------------|----------------------|--------------------|----------------------------|
| **2 Rounds (Guided)** | 0.52 | 0.018 | 0.35 | 0.120 | GPT-5.5 excels in early few-shot trajectory fitting |
| **4 Rounds (Guided)** | 0.58 | 0.006 | 0.46 | 0.050 | GPT-5.5 explanation score plateaus early |
| **8 Rounds (Guided)** | 0.58 | 0.003 | 0.54 | 0.022 | Opus-4.7 steadily refines physical models with data |
| **16 Rounds (Guided)** | 0.59 | **0.002** | **0.61** | 0.010 | Opus-4.7 surpasses in conceptual score; GPT lowest MSE |
| **16 Rounds (Random Control)** | 0.44 | 0.035 | 0.42 | 0.080 | Performance drops sharply without active interventions |

### Key Findings
- **Decoupling of Predictive Accuracy and Conceptual Grasp**: GPT-5.5 achieves the lowest overall trajectory MSE (0.002), yet its conceptual explanation score (0.59) falls behind Claude-Opus-4.7 (0.61). GPT-5.5 plateaus on conceptual explanation after round 4 while continuing to drive down trajectory MSE, demonstrating a tendency to fit data without revising its qualitative physical hypothesis. In contrast, Claude-Opus-4.7 exhibits monotonic gains in conceptual understanding across rounds, achieving higher overall pass@$k$ (50% vs 36.4% at pass@5).
- **Substantial Gap in Open-Source Capabilities**: Leading open-source models lag commercial frontier models significantly. The top-performing open model, Qwen3.5-397B, achieves only a 9.1% pass@5 rate, while others (LLaMA-3.3, GPT-OSS) achieve 0%. Furthermore, open-source models show virtually no performance difference between guided and random experimentation, indicating an inability to translate prior observations into targeted discriminative experiments.
- **Universal Failure on Latent Structure**: All benchmarked agents fail completely on worlds containing latent physical entities—such as three hidden particle species, invisible dark matter halos, or extra compact dimensions. Faced with unexplained dynamical residuals, models consistently attribute anomalies to measurement noise or increase couplings of visible particles rather than postulating unobserved physical degrees of freedom.

## Highlights & Insights
- **Active Discovery Sandbox Free from Memorization**: By creating 22 synthetic worlds governed by non-standard operators within an interactive simulator, the benchmark prevents pretraining memorization and strictly tests genuine scientific inquiry.
- **Dual-Axis Evaluation Decouples Fitting from Science**: Demonstrates that tracking trajectory MSE alone rewards black-box curve fitting, establishing that rubric-judged conceptual scoring is indispensable for evaluating scientific understanding.
- **Cognitive Attribution of Failure Modes**: Systematic categorization of 50 failed frontier runs reveals stark qualitative differences: GPT-5.5 primarily fails due to "prior hypothesis class misspecification" (45%) and "numerical integrator singularities" (40%), whereas Claude-Opus-4.7 struggles with "non-discriminative experimental designs" (27%) and "code implementation discrepancies" (17%).

## Limitations & Future Work
- **Small-Scale Classical Physics Scope**: Simulated worlds are restricted to classical particle dynamics ($N \le 35$) without continuum mechanics, quantum phenomena, or realistic instrumental systematic biases.
- **Single LLM Judge Reliance**: Conceptual scoring depends on Claude-Opus-4.6; while verified against Claude-specific bias across round budgets, future iterations would benefit from multi-judge consensus or automated formal proof verification.
- **Test-Time Search and RL Generalization**: The substantial gap between pass@1 and pass@5 indicates strong potential for reinforcement learning and test-time search, though whether RL gains on DiscoverPhysics transfer to real-world scientific discovery remains an open question.

## Related Work & Insights
- **vs NewtonBench & PhysGym**: Prior physics discovery benchmarks tweak parameters of textbook equations (e.g., changing gravity constants or pendulum lengths) or provide explicit variable names; DiscoverPhysics introduces non-standard functional forms (fractional Laplacians, screening, hidden species) where the underlying operator must be discovered from scratch.
- **vs Symbolic Regression (LLM-SR, KeplerAgent)**: Symbolic regression searches for equations that interpolate existing data points; DiscoverPhysics probes the full scientific loop of experimental intervention, variable isolation, and conceptual comprehension.
- **vs DiscoveryWorld & The AI Scientist**: Unlike text-based simulated laboratories or open-ended paper-writing pipelines judged without ground truth, DiscoverPhysics evaluates agents against exact mathematical equations of motion and objective test-particle trajectory rollouts.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers an interactive scientific discovery benchmark based on non-canonical physics worlds to eliminate pretraining memorization]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluates 11 frontier models across 22 worlds with comprehensive noise ablations, guided vs random controls, and detailed failure-mode taxonomies]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical formulation, compelling scientific motivation, and incisive analysis of the decoupling between curve fitting and conceptual understanding]
- Value: ⭐⭐⭐⭐⭐ [Provides a rigorous, extensible evaluation standard for autonomous AI for Science agents]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] AtomMOF: All-Atom Flow Matching for MOF-Adsorbate Structure Prediction](atommof_all-atom_flow_matching_for_mof-adsorbate_structure_prediction.md)

</div>

<!-- RELATED:END -->

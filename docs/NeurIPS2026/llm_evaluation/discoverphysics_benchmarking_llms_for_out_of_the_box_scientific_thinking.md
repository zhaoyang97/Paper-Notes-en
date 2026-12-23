---
title: >-
  [Paper Note] DiscoverPhysics: Benchmarking LLMs for Out-of-the-Box Scientific Thinking
description: >-
  [NeurIPS 2026][LLM Evaluation][scientific discovery benchmark] DiscoverPhysics is an interactive discovery benchmark featuring 22 simulated worlds with non-canonical physics (screened forces, fractional Laplacians, dark matter, and extra dimensions), evaluating LLMs through multi-round active experimentation, trajectory MSE, and expert-rubric-judged conceptual explanations.
tags:
  - "NeurIPS 2026"
  - "LLM Evaluation"
  - "scientific discovery benchmark"
  - "active experimental design"
  - "physical law inference"
  - "N-body simulator"
  - "dual evaluation framework"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/discoverphysics_benchmarking_llms_for_out_of_the_box_scientific_thinking/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/discoverphysics_benchmarking_llms_for_out_of_the_box_scientific_thinking/) for clean math rendering, diagrams, and cross-venue search.

# DiscoverPhysics: Benchmarking LLMs for Out-of-the-Box Scientific Thinking

**Conference**: NeurIPS 2026  
**arXiv**: [2605.26087](https://arxiv.org/abs/2605.26087)  
**Code**: [https://github.com/polymathic-ai/DiscoverPhysics](https://github.com/polymathic-ai/DiscoverPhysics)  
**Area**: LLM Evaluation  
**Keywords**: scientific discovery benchmark, active experimental design, physical law inference, N-body simulator, dual evaluation framework  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/discoverphysics_benchmarking_llms_for_out_of_the_box_scientific_thinking/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/discoverphysics_benchmarking_llms_for_out_of_the_box_scientific_thinking/)  

## TL;DR
DiscoverPhysics is an interactive discovery benchmark featuring 22 simulated worlds with non-canonical physics (screened forces, fractional Laplacians, dark matter, and extra dimensions), evaluating LLMs through multi-round active experimentation, trajectory MSE, and expert-rubric-judged conceptual explanations.

## Background & Motivation
Frontier large language models have demonstrated remarkable proficiency on academic mathematics competitions, automated code generation, and graduate-level scientific question answering, with benchmarks like GPQA recording over 90% accuracy. However, static evaluations predominantly probe a model's capacity to retrieve, synthesize, and reason over existing human scientific knowledge that was present during pretraining. Authentic scientific discovery in the empirical physical sciences demands an entirely different capability profile: formulating novel hypotheses, designing targeted and informative experiments, iteratively revising beliefs in the face of observational noise, and abandoning preconceived classical principles when confronted with anomalous measurements. Existing physics benchmarks such as NewtonBench and PhysGym either parameter-shift canonical equations or restrict exploration to predefined variable families, allowing models to succeed through prior memory retrieval or generic symbolic regression without demonstrating genuine conceptual scientific reasoning.

The core tension in evaluating automated scientific discovery lies in the frequent decoupling between empirical predictive curve fitting and true conceptual understanding. Throughout the history of science, phenomenological models have often fit observational data well before the underlying physical mechanism was comprehended—for example, the empirical development of Lorentz transformations prior to Einstein's formulation of the invariant speed of light, or empirical energy conservation observations prior to Noether's theorem linking conservation laws to continuous symmetries. Evaluating discovery agents solely via predictive accuracy like trajectory mean squared error (MSE) incentivizes high-degree polynomial interpolation that fits noisy observations while remaining blind to the governing field operators, underlying symmetries, or hidden degrees of freedom.

This paper tackles the challenge by placing language model agents inside synthetic simulated universes whose governing dynamics deliberately diverge from standard textbook laws, thereby stripping away pre-trained physical memory priors. **Core idea: build DiscoverPhysics, an interactive simulation benchmark of 22 worlds with non-standard force laws, where agents autonomously place probe particles, design multi-round experiments, and fit parameters to discover hidden laws, evaluated under a dual framework combining held-out trajectory extrapolation MSE with an expert-rubric LLM explanation score.**

## Method

### Overall Architecture
The DiscoverPhysics benchmarking pipeline integrates a suite of non-standard physical worlds, a differentiable high-precision N-body simulation engine, and an interactive agent protocol coupled with a dual evaluation scheme. For any given world, the benchmark does not store static trajectory datasets; instead, all particle trajectories are numerically integrated on the fly upon the agent's experimental request. The agent operates in a black-box environment with a fixed budget of interaction rounds (typically up to $N=16$). In each round, the agent proposes an experiment specifying the initial positions, velocities, generalized interaction charges, and measurement times of controllable probe particles. The simulator returns the resulting trajectories corrupted by Gaussian observation noise. The agent can also invoke an integrated least-squares parameter-fitting tool to evaluate candidate equations. Upon exhausting its experimental budget, the agent submits a natural-language conceptual explanation and a Python rollout function `discovered_law`.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Unknown World Initialization<br/>Hidden governing force and particle species"] --> B["1. Non-Canonical Physical Worlds<br/>22 simulated worlds with unconventional field operators"]
    B --> C["2. Closed-Loop Interactive Experimentation<br/>Agent-designed probe ICs, times, and parameter fitting"]
    C --> D["Differentiable N-body Simulator<br/>4th-order Yoshida symplectic integrator + noise"]
    D -->|Noisy trajectory feedback and fit diagnostics| C
    C -->|Budget exhausted: submit code and explanation| E["3. Dual Evaluation Framework<br/>Held-out trajectory MSE + expert rubric LLM scoring"]
    E --> F["Benchmark Output<br/>pass@k and decoupling analysis"]
```

### Key Designs

**1. Non-Canonical Physical Worlds: Breaking textbook priors to test de novo hypothesis generation**
To prevent models from simply retrieving known physics from pretraining memory, the benchmark curates 22 distinct worlds (11 public, 11 private) governed by deliberate non-standard interactions spanning four core categories:
1. **Unconventional spatial operators and potentials**: `gravity` implements a 2D logarithmic potential where the central force decays as $1/r$ rather than $1/r^2$; `yukawa` features a static screened Helmholtz operator $\nabla^2\phi - \phi/\lambda^2 = \text{source}$ exhibiting exponential short-range suppression; and `fractional` realizes a fractional Laplacian $-(-\nabla^2)^\alpha$ leading to anomalous long-range decay;
2. **Hidden unobserved degrees of freedom**: `three_species` embeds 3 hidden particle classes with distinct cross-couplings (including repulsive interactions) among fixed background particles; and `dark_matter` introduces an invisible dark matter halo (10 hidden sources among 20 visible particles) whose existence must be deduced purely from anomalous probe accelerations;
3. **Broken spacetime symmetries and background drift**: `ether` superimposes a global preferred-direction uniform drift velocity onto a central force, breaking rotational isotropy; and `hubble` incorporates a radially expanding, position-dependent background flow $H(\mathbf{r})$;
4. **Time-dependent couplings and compactified extra dimensions**: `oscillator` imposes a periodically reversing gravitational constant $G(t) = G_0 \cos(\omega t + \varphi)$; and `extra_dimensions` embeds a compactified dimension producing a crossover from $1/r^2$ at small separations to $1/r$ at large distances via Kaluza-Klein image sums.

**2. Closed-Loop Interactive Experimentation: Active causal interventions with noisy updates**
To test experimental design rather than passive regression, the simulator models generalized particle charges as independent source and response components:
$$\mathbf{F}_{i \leftarrow j} = F_{\mathrm{mag}}\left(r_{ij}, \mathbf{q}_i, \mathbf{q}_j, t\right) \hat{\mathbf{r}}_{ij}, \quad \mathbf{q}_i \equiv (s_i, c_i)$$
Here $s_i$ governs field generation strength, while $c_i$ sets the inertial response to external fields. This formulation enables agents to deploy neutral test probes ($s_i = 0, c_i \neq 0$) to map background fields without perturbing source configurations, or alter charge ratios to decouple inertial mass from coupling strength. Integration uses a symplectic 4th-order Yoshida scheme ensuring long-term phase-space conservation. Training trajectories incorporate 5% Gaussian position noise ($\sigma = 0.05$). Agents actively select measurement durations and probe initial phase-space coordinates across rounds, utilizing an integrated `scipy.optimize` least-squares fitting tool to test functional hypotheses against accumulated logs before finalizing their models.

**3. Dual Evaluation Framework: Disentangling empirical curve fitting from conceptual understanding**
Because flexible numerical approximators can minimize trajectory error without capturing the true generative mechanism, DiscoverPhysics introduces a dual-axis metric:
- **Normalized Trajectory MSE**: Measures numerical generalization by executing the agent's Python ODE implementation on held-out, noise-free test particles and normalizing by the spatial variance of test trajectories:
$$\text{Norm-MSE} = \frac{\frac{1}{T}\sum_{t=1}^T \|\hat{\mathbf{r}}(t) - \mathbf{r}(t)\|^2}{\mathrm{Var}(\mathbf{r}_{\text{test}})}$$
- **Expert-Rubric Explanation Score**: An independent judge model (Claude Opus 4.6, held out from the benchmarked agent baselines) scores the agent's natural-language summary against a detailed human-written rubric spanning 0 to 10 points. The rubric evaluates whether the agent identified the correct differential operator, screening length $\lambda$, broken symmetry, or latent particle species. A world is classified as passed if normalized MSE $< 0.1$ and explanation score $\ge 0.9$. The expected passing fraction across $k$ attempts, $\text{pass}@k$, is computed via bootstrap resampling over 5 independent runs.

## Key Experimental Results

### Main Results
The benchmark evaluates 11 commercial and open-source models under default reasoning effort and sampling parameters across 22 simulated worlds with 5 random seeds per world.

| Model Type | Model | $\langle\text{Explanation}\rangle \uparrow$ | Norm $\langle\text{MSE}\rangle \downarrow$ | pass@1 (%) $\uparrow$ | pass@3 (%) $\uparrow$ | pass@5 (%) $\uparrow$ |
|---|---|---|---|---|---|---|
| Proprietary | **claude-opus-4-7** | **0.61 ± 0.03** | 0.010 | **26.4 ± 0.3** | **43.1 ± 0.2** | **50.0** |
| Proprietary | **gpt-5.5** | 0.59 ± 0.03 | **0.002** | 21.7 ± 0.2 | 30.8 ± 0.1 | 36.4 |
| Proprietary | claude-sonnet-4-6 | 0.28 ± 0.02 | 2.800 | 1.8 ± 0.1 | 5.5 ± 0.1 | 9.1 |
| Proprietary | gpt-5.4 | 0.29 ± 0.03 | 6.700 | 0.9 ± 0.1 | 2.7 ± 0.1 | 4.5 |
| Proprietary | claude-haiku-4-5 | 0.23 ± 0.02 | 3.100 | 0.0 | 0.0 | 0.0 |
| Open-source | Qwen3.5-397B-A17B | 0.33 ± 0.03 | 0.100 | 4.5 ± 0.1 | 8.6 ± 0.01 | 9.1 |
| Open-source | Kimi-K2.5 | 0.29 ± 0.02 | 0.800 | 2.6 ± 0.1 | 6.8 ± 0.1 | 9.1 |
| Open-source | Qwen3-235B-A22B | 0.24 ± 0.02 | 1.000 | 1.0 ± 0.1 | 2.7 ± 0.1 | 4.5 |
| Open-source | gpt-oss-120b | 0.22 ± 0.02 | 1.600 | 0.0 | 0.0 | 0.0 |
| Open-source | gpt-oss-20b | 0.14 ± 0.02 | 0.700 | 0.0 | 0.0 | 0.0 |
| Open-source | Llama-3.3-70B | 0.10 ± 0.01 | 14.100 | 0.0 | 0.0 | 0.0 |

### Ablation Study
To investigate whether performance stems from strategic experimental design or merely passive inference over trajectory data, the authors compare agent-guided experiments with randomized grid placement, and conduct noise stress tests up to 50% observation noise.

| Configuration & Ablation | Model | Explanation Score | Norm MSE | pass@3 (%) | Key Observation & Mechanism |
|---|---|---|---|---|---|
| Guided Experimentation (16 rounds) | claude-opus-4-7 | **0.61** | 0.010 | **43.1%** | Monotonic gains across rounds; adapts probe scale to discriminate hypotheses |
| Random Grid Sampling (16 rounds) | claude-opus-4-7 | 0.42 | 0.080 | 18.2% | Performance drops sharply without active phase-space targeting |
| Guided Experimentation (16 rounds) | gpt-5.5 | 0.59 | **0.002** | 30.8% | Exceptional MSE; explanation score plateaus after round 4 due to early lock-in |
| Random Grid Sampling (16 rounds) | gpt-5.5 | 0.48 | 0.015 | 22.7% | Retains strong numerical fitting despite uninformative experiment placement |
| Guided Experimentation (Open-source) | Qwen3.5-397B | 0.33 | 0.100 | 8.6% | Minimal divergence between guided and random runs, indicating weak experimental planning |
| 50% Severe Observation Noise (Ether) | claude-opus-4-7 | 0.75 | 0.045 | 35.0% | Explicitly identifies noise and increases probe count/duration to filter stochasticity |

### Key Findings
- **Decoupling of predictive accuracy and conceptual insight**: gpt-5.5 attains the lowest overall normalized MSE (0.002), demonstrating unmatched numerical optimization. However, claude-opus-4-7 achieves higher conceptual explanation scores (0.61 vs. 0.59) and higher overall pass rates (50.0% vs. 36.4% at pass@5). While gpt-5.5 locks into an initial law family by round 4 and focuses on numerical parameter fitting, claude-opus-4-7 continues revising its physical hypotheses across experimental rounds.
- **Systematic failure on latent physical structure**: Frontier models frequently succeed on explicit forces (e.g., 2D logarithmic gravity), but universally stumble when worlds contain unobserved latent degrees of freedom—such as dark matter haloes, three-species interactions, or compactified extra dimensions—rarely hypothesizing invisible sources without explicit prompting.
- **Substantial capability chasm in open-source models**: Open-source models show virtually no performance difference between active experimentation and random sampling, solving at most 9.1% of worlds under 5 attempts and struggling to extract valid physical principles from noisy time-series data.

## Highlights & Insights
- **Shifting the scientific evaluation paradigm from memory retrieval to de novo discovery**: By generating simulated universes with non-standard dynamics, DiscoverPhysics eliminates data contamination and forces agents to engage in genuine hypothesis generation and Popperian refutation.
- **Operationalizing the boundary between curve fitting and causal understanding**: The benchmark clearly reveals the failure modes of standard ML metrics: an agent can achieve near-zero trajectory prediction error using ad-hoc terms while completely misidentifying the true spatial differential operators.
- **Systematic cognitive bottleneck taxonomy**: The study classifies failed agent runs into seven distinct capability dimensions, demonstrating that gpt-5.5 primarily fails due to restricted hypothesis priors and numerical integrator stiffness, whereas claude-opus-4-7 struggles more with discriminatory experiment design and self-monitoring.

## Limitations & Future Work
- **Scale and physical complexity of environments**: All 22 environments are relatively small-scale N-body particle systems ($N \le 35$) without realistic continuum hydrodynamics, instrumental detector optics, or quantum field effects.
- **Reliance on a single LLM judge for explanation scoring**: Conceptual understanding relies on Claude Opus 4.6 evaluating text against rubrics; while cross-model evaluations confirm consistent ranking across families, multi-judge ensembles or formal symbolic equivalence verification would provide greater validation.
- **Reinforcement learning for scientific experimentation**: The large gap between pass@1 and pass@5 indicates high variance across exploration trajectories, suggesting that reinforcement learning fine-tuning on experimental trajectories could significantly enhance autonomous discovery strategies.

## Related Work & Insights
- **vs. GPQA / MMLU-STEM**: Static STEM benchmarks test whether models remember graduate-level facts and solve textbook equations; DiscoverPhysics tests whether an agent can discover unknown, non-textbook physical laws through closed-loop experimentation.
- **vs. NewtonBench / PhysGym**: Prior interactive physics benchmarks modify constants in canonical formulas or provide pre-structured variable lists; DiscoverPhysics requires discovering entirely non-canonical differential operators and identifying latent, unobserved particle classes.
- **vs. Symbolic Regression (LLM-SR / PySR)**: Symbolic regression fits mathematical expressions to static input tables, often producing complex unphysical interpolations; DiscoverPhysics demands active experimental intervention, noise mitigation, and qualitative mechanistic explanation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a pioneering benchmark for autonomous scientific discovery using non-canonical physical universes.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 11 frontier models across 22 simulated worlds with extensive guided vs. random ablations, noise stress tests, and cognitive failure taxonomy.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous scientific argumentation, precise mathematical formulation, and deep philosophical insights on empirical fitting versus physical explanation.
- Value: ⭐⭐⭐⭐⭐ Delivers an indispensable open-source platform and benchmark for tracking future progress toward fully autonomous AI scientists.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Benchmarking and Improving Monitors for Out-Of-Distribution Alignment Failure in LLMs](https://en.papernotes.org/NeurIPS2026/llm_evaluation/benchmarking_and_improving_monitors_for_out-of-distribution_alignment_failure_in/)
- [\[NeurIPS 2026\] BBOWP-Bench: Evaluating LLMs on Black-Box Optimization Word Problems](https://en.papernotes.org/NeurIPS2026/llm_evaluation/bbowp-bench_evaluating_llms_on_black-box_optimization_word_problems/)
- [\[ACL 2026\] ResearchBench: Benchmarking LLMs in Scientific Discovery via Inspiration-Based Task Decomposition](../../ACL2026/llm_evaluation/researchbench_benchmarking_llms_in_scientific_discovery_via_inspiration-based_ta.md)
- [\[NeurIPS 2026\] SciR: A Controllable Benchmark for Scientific Reasoning in LLMs](https://en.papernotes.org/NeurIPS2026/llm_evaluation/scir_a_controllable_benchmark_for_scientific_reasoning_in_llms/)
- [\[NeurIPS 2026\] RxnOptBench: Benchmarking LLMs for Reaction-Condition Optimization in Organic Methodology](https://en.papernotes.org/NeurIPS2026/llm_evaluation/rxnoptbench_benchmarking_llms_for_reaction-condition_optimization_in_organic_met/)

</div>

<!-- RELATED:END -->

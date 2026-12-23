---
title: >-
  [Paper Note] EurekaBench: Measuring Agentic Ability to Discover New Scientific Insights
description: >-
  [ICLR 2027][LLM Evaluation][Scientific Discovery Benchmark] EurekaBench evaluates AI agents across 26 long-horizon tasks and 306 expert-verified insight questions in six scientific domains, revealing that frontier agents approach human predictive accuracy (47.4% vs. 48.8%) while lagging sharply on scientific constraints and insights (29.8% vs. 63.7% conditioned score).
tags:
  - ICLR 2027
  - LLM Evaluation
  - Scientific Discovery Benchmark
  - Agent Evaluation
  - Mechanism Discovery
date: 2026-12-19
content_hash: 9dc4bcb6e2d241a2
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/eurekabench_measuring_agentic_ability_to_discover_new_scientific_insights/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/eurekabench_measuring_agentic_ability_to_discover_new_scientific_insights/) for clean math rendering, diagrams, and cross-venue search.

# EurekaBench: Measuring Agentic Ability to Discover New Scientific Insights

**Conference**: ICLR 2027  
**arXiv**: [2610.00492](https://arxiv.org/abs/2610.00492)  
**Area**: LLM Evaluation  
**Keywords**: Scientific Discovery Benchmark, Agent Evaluation, Mechanism Discovery, Scientific Insights, Long-Horizon Experimentation  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/eurekabench_measuring_agentic_ability_to_discover_new_scientific_insights/](https://en.papernotes.org/ICLR2027/llm_evaluation/eurekabench_measuring_agentic_ability_to_discover_new_scientific_insights/)  

## TL;DR
EurekaBench introduces a cross-domain benchmark of 26 long-horizon experimental tasks and 306 expert-verified insight questions across six scientific fields, showing that frontier AI agents nearly match human scientists in predictive accuracy (47.4% vs. 48.8%) yet fall far short on scientific constraints and deriving extrapolatable scientific insights (top conditioned score 29.8% vs. 63.7% for humans).

## Background & Motivation
Recent AI agents have achieved notable wins on scientific tasks with explicit objectives and verifiable outcomes, leveraging program search and numerical optimization frameworks such as AlphaEvolve to improve algorithms or fit experimental measurements. Scientific progress, however, requires more than accurate prediction: researchers seek interpretable mechanisms that explain anomalous observations, generalize to related regimes, and open new directions of inquiry. Recent voices in mathematics and the sciences have warned that optimizing solely for verifiable accuracy can create a misalignment between modern AI usage and the explanatory methods that historically drive scientific understanding.

Existing benchmarks such as ScienceAgentBench, MLE-bench, PaperBench, DiscoveryBench, and PhysGym primarily assess tool use, paper replication, static equation recovery, or numerical gains over baselines. Operationalizing open-ended scientific insight discovery remained rare for two reasons: real frontier research problems seldom admit a single canonical ground-truth formula, making automated grading difficult, and building realistic interactive simulators that reflect active research questions requires sustained collaboration with practicing domain scientists.

With frontier LLMs capable of long-horizon coding and experimentation—and with high-fidelity open-source simulators now available across neuroscience, plasma physics, astrophysics, and beyond—evaluating the full loop from observation to mechanism and insight has become feasible. The authors first interviewed 15 experienced scientists across 10 universities and 8 fields to pinpoint mechanism discovery as a high-value research stage, then partnered with 10 of those experts to build EurekaBench. **Core idea: formalize open-ended scientific discovery as long-horizon interactive experimentation from anomalous initial observations, and decouple data fitting from scientific understanding via a three-axis evaluation of scientific constraints, held-out predictive accuracy, and simulator-backed agentic judging of scientific insights.**

## Method

### Overall Architecture
Each task in EurekaBench is formulated as a tuple $\mathcal{T} = (x, o_1, \mathcal{E}, R)$, where $x$ specifies the scientific background, instructions, and compute/iteration budgets, $o_1$ presents initial observations that challenge existing understanding, $\mathcal{E}$ is an interactive domain simulator packaged in an Apptainer image with a command-line interface, and $R$ scores submissions against an expert-authored rubric $\mathcal{C}$. Starting from $o_1$, the scientist agent iteratively issues experimental queries to $\mathcal{E}$, inspects the returned observations, and revises its hypotheses in a reverse-engineering loop.

At the end of the run, the agent submits three required artifacts: `mechanism.md` explaining the causal logic, `mechanism.py` providing an executable implementation for held-out testing, and `experiments.log` documenting the investigation alongside up to 1 GB of supporting evidence. Evaluation then proceeds along three axes: two independent agentic judges verify whether the mechanism obeys domain-specific scientific constraints (SC), `mechanism.py` is executed on held-out test data to measure predictive accuracy (PA), and the judges—given access to the same simulator $\mathcal{E}$ while keeping the submitted mechanism fixed—test whether each expert-curated scientific insight (SI) can be rigorously derived from the mechanism.

### Key Designs

**1. Realistic cross-domain environments and semi-open frontier problems: grounding evaluation in active research**

Many prior discovery benchmarks either rely on simplified synthetic worlds that lack domain realism or revisit textbook laws already memorized during pretraining. EurekaBench was co-designed through multiple rounds of iteration with 10 PhD-level experts from leading research institutions, yielding 26 recent, high-value problems across six domains: neuroscience (10), astrophysics (7), plasma physics (3), computer science (3), geophysics (2), and chemistry (1). Crucially, these problems are semi-open: human scientists have found mechanisms that partially explain the initial observations and yield meaningful insights, yet the underlying questions remain actively researched. Evaluation therefore grades whether a proposed mechanism explains the observations and supports valuable insights rather than matching one rigid ground-truth equation.

Each problem exposes a research-grade simulator or computational environment through a standardized CLI inside an Apptainer container: c302 and TRIBE v2 for neuroscience; FEniCSx and HBV for geophysics; TORAX and coupled TORAX–TokaMaker–GPEC for plasma physics; CAMELS and The DREAMS Project for astrophysics; LoRA fine-tuning and TransformerLens activation patching on open-weight LMs for computer science; and AIMNet2-rxn for organic reaction pathways in chemistry (sanity-checked against DFT across 30 reference transition states from three organocatalytic reactions, with 29/30 remaining first-order saddle points at 0.07–0.48 Å heavy-atom RMSD).

**2. Closed-loop experimentation and three-artifact submission protocol: separating prediction from causal explanation**

Evaluating only a prediction script invites black-box fitting without physical understanding, whereas grading only prose reports cannot verify quantitative validity. Each agent runs with one H100 GPU, a 4-hour wall-clock limit, and up to 1,000 iterations; web search is permitted but access to the underlying source papers and literature aggregators is blocked. Upon completion, the agent must deliver `mechanism.md` (spelling out the causal chain, the physical role of every ingredient and fitted parameter, supporting evidence, and rejected alternatives), `mechanism.py` (executable test-set predictor), and `experiments.log` (a laboratory notebook recording questions, configurations, unexpected findings, and informative failures), with saved evidence capped at 1 GB; missing any deliverable or exceeding the cap yields a score of 0. Requiring all three artifacts allows judges to inspect what the code actually does rather than taking narrative claims at face value.

**3. Three-axis scoring and interactive dual agentic judges: enforcing scientific validity before rewarding accuracy and insights**

To prevent high predictive accuracy from masking unscientific models, EurekaBench evaluates mechanisms on scientific constraint tests (SC), predictive accuracy (PA), and scientific insights (SI). SC checks whether the mechanism respects fundamental domain assumptions, passing only when every constraint is satisfied ($b_{\mathrm{SC}} = n_{\mathrm{SC}}$). PA executes `mechanism.py` on held-out test data and averages normalized $[0, 1]$ rubric scores ($S_{\mathrm{PA}} = p_{\mathrm{PA}} / n_{\mathrm{PA}}$). SI measures the fraction of 306 expert-verified yes/no questions ("Does the discovered mechanism explain/establish...?") that can be derived with complete evidence ($S_{\mathrm{SI}} = p_{\mathrm{SI}} / n_{\mathrm{SI}}$). Because a mechanism that violates basic domain constraints is scientifically invalid, the overall conditioned score gates PA and SI on passing all SC checks:

$$S_{\text{conditioned}} = \begin{cases} \dfrac{p_{\mathrm{PA}} + p_{\mathrm{SI}}}{n_{\mathrm{PA}} + n_{\mathrm{SI}}} & \text{if } b_{\mathrm{SC}} = n_{\mathrm{SC}}, \\ 0 & \text{otherwise.} \end{cases}$$

Because static text-only judges can be misled by confident prose, EurekaBench uses Claude Opus 4.8 and GPT 5.6 Sol as two independent agentic judges equipped with the same environment interface $\mathcal{E}$. Judges are strictly prohibited from modifying or extending the submitted mechanism; they run additional verification experiments to confirm whether each insight genuinely follows from the mechanism's own components, rejecting unverified assertions or prior-knowledge answers. Final conditioned scores average the two judges.

## Key Experimental Results

### Main Results
The authors evaluate seven frontier models (at maximum reasoning effort) across three agent harnesses—Claude Code, Codex, and the OpenHands Agent SDK—against human scientists' current solutions. PA and SI are reported unconditionally, while SC failures count completed tasks failing either judge's scientific constraint checks out of 26 problems.

| Agent (Harness) | Conditioned Score (%) | Predictive Accuracy (%) | Scientific Insights (%) | SC Failures ↓ | Avg. Calls | Avg. Cost ($) |
|---|---|---|---|---|---|---|
| Claude Fable 5.1 (Claude Code) | **29.8** | **47.4** | **42.4** | 15/26 | 104 | 23.96 |
| GPT 6 Astra (Codex) | 28.7 | **47.4** | 29.4 | **10/26** | 149 | 24.62 |
| Claude Opus 5 (Claude Code) | 27.3 | 42.9 | 36.2 | 15/26 | 166 | 17.56 |
| GPT 5.6 Sol (Codex) | 19.4 | 41.9 | 25.9 | 17/26 | 55 | 2.23 |
| Claude Opus 4.8 (Claude Code) | 18.4 | 42.7 | 26.9 | 16/26 | 93 | 9.75 |
| DeepSeek V4 Flash (OpenHands) | 14.6 | 29.9 | 24.4 | 15/26 | 206 | 1.24 |
| Kimi K3 (OpenHands) | 12.9 | 28.8 | 25.2 | 16/26 | 185 | 7.19 |
| Human scientist | 63.7 | 48.8 | 69.7 | 0/26 | – | – |

### Ablation Study
To test whether higher predictive accuracy implies stronger scientific insight, the authors compute within-problem Kendall's $\tau_b$ correlation and rank-reversal rates between PA and SI (excluding ties, with 95% confidence intervals from 20,000 whole-problem bootstrap samples and Holm-adjusted permutation $p$-values):

| Judge Configuration | Kendall's $\tau_b$ (95% CI) | PA–SI Reversals (%) (95% CI) | Adjusted $p$ |
|---|---|---|---|
| Both judges (average) | 0.20 [0.07, 0.32] | 39.9 [33.2, 46.5] | 0.008 |
| Claude Opus 4.8 | 0.15 [0.03, 0.26] | 41.8 [35.3, 48.4] | 0.054 |
| GPT 5.6 Sol | 0.15 [0.01, 0.29] | 42.8 [34.3, 51.9] | 0.054 |

The authors also ablate task guidance on Claude Fable 5.1 across two problems (neural dynamics in neuroscience and ARC tokamak in plasma physics):

| Guidance Setting | Neural Dynamics SI Gain ($\Delta$) | ARC Tokamak SI Gain ($\Delta$) | Note |
|---|---|---|---|
| `+goal` (emphasizing extrapolatable mechanisms) | +10.0% | +7.9% | General scientific-goal prompting yields moderate SI gains |
| `+insights` (explicitly listing insight questions) | +32.5% | +15.8% | Unnatural oracle setup; shows strong optimization given explicit targets, weak open-ended discovery |

### Key Findings
- **Predictive accuracy decouples sharply from scientific insight**: Claude Fable 5.1 and GPT 6 Astra both reach 47.4% PA—nearly matching the 48.8% human reference—yet score only 42.4% and 29.4% on SI versus 69.7% for human scientists. Within astrophysics, the five closed-source agents cluster tightly at 67.1%–69.8% domain-average PA while spanning 33.6% to 63.4% in SI, and across all problems the higher-PA agent scores lower on SI in 39.9% of non-tied comparisons.
- **Basic scientific constraints are routinely violated**: Except for GPT 6 Astra (10/26 failures), every frontier agent fails scientific constraint tests on more than half of the 26 tasks (15/26 to 17/26), zeroing out their conditioned scores and capping the best overall score at 29.8%.
- **Agents discover far fewer insights during experimentation than judges can later extrapolate**: When judges evaluate submissions without simulator access—crediting only insights explicitly tested during the experimentation loop—every agent drops markedly. Claude Fable 5.1 shows the widest gap, falling from 42.4% mechanism-derived SI to 22.7% experimentation-derived SI; in 6.7% of cases, judges credit insights in experiment logs that the final mechanism itself fails to derive.
- **Expert review identifies four recurring failure modes**: Inspecting logs from Claude Fable 5.1 and GPT 6 Astra, domain experts highlight four primary shortcomings (expanded to 10 categories in Appendix D.3): overreliance on unjustified preselected choices (e.g., picking neuronal readouts without verifying circuit relevance), treating parameter optimization as mechanism discovery (e.g., fitting synaptic strengths in zigzag foraging), failing to run targeted experiments to resolve uncertainty (e.g., noting a possible diffusivity-floor artifact in ARC tokamak without testing a lower floor), and stopping at surface observations without exploring new regimes. Encouragingly, agents also exhibit four positive practices, including using controls to rule out alternatives and revising models after experimental feedback.

## Highlights & Insights
- **Turning scientific understanding into a concrete evaluation protocol**: Rather than critiquing AI creativity in the abstract, the authors collaborate with 10 domain experts to operationalize "eureka moments" into 306 verifiable insight-derivation questions gated by domain common-sense constraints, quantitatively proving that fitting data does not equal scientific insight.
- **Simulator-equipped agentic judging**: Giving independent judge agents access to the same simulator—while forbidding edits to the submitted mechanism—prevents eloquent but ungrounded explanations from earning credit. This verification pattern transfers naturally to causal discovery, scientific hypothesis review, and mechanistic interpretability benchmarks.
- **Dual-lens diagnosis of experimentation vs. mechanism extrapolation**: Comparing simulator-backed mechanism judging against no-simulator log judging separates models that happen to encode extrapolatable structure from agents that actively run informative experiments, providing a clear diagnostic signal for future RL training environments.

## Limitations & Future Work
- **Incomplete coverage of alternative discovery paths**: The authors note that the same initial observations can legitimately lead to different mechanisms and insights; any valid finding outside the 306 expert-selected rubric questions currently receives no SI credit.
- **Capability limits and leniency of agentic judges**: SI grading is bounded by the scientific reasoning of Claude Opus 4.8 and GPT 5.6 Sol. Qualitative expert audits indicate that automated judges can still be overly generous toward confident claims—for example, a fusion expert rated Claude Fable 5.1's top-scoring ARC tokamak submission closer to a master's student's work than that of an independent researcher.
- **Domain skew and potential pretraining exposure**: Neuroscience (10 tasks) and astrophysics (7 tasks) account for nearly two-thirds of the benchmark, whereas chemistry has only 1 task and geophysics has 2; moreover, blocking source papers during web search cannot rule out pretraining exposure to the underlying studies.
- **Training agents for insight discovery**: A promising next step is building reinforcement learning environments over these interactive simulators where rewards incentivize uncertainty-reducing experiments and evidence-backed extrapolation rather than pure test-set error reduction.

## Related Work & Insights
- **vs DiscoveryBench / LLM-SRBench**: Those benchmarks focus on recovering hypotheses or symbolic equations from static datasets, whereas EurekaBench requires autonomous multi-step experimentation in live domain simulators and evaluates extrapolatable scientific insights beyond equation recovery.
- **vs MLE-bench / PaperBench / ScienceAgentBench**: These suites measure scientific software engineering, paper replication, or numerical gains over fixed baselines; EurekaBench targets the exact blind spot of metric-driven optimization by gating scores on scientific constraints and insight derivation.
- **vs PhysGym / DiscoveryWorld / BoxingGym / DiscoverPhysics**: While these also study interactive discovery and explanatory knowledge, they mostly rely on synthetic environments, virtual worlds, or simplified noncanonical physics; EurekaBench connects agents directly to research-grade simulators (c302, TORAX, FEniCSx, CAMELS, AIMNet2-rxn) and active frontier problems.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First benchmark to decouple scientific constraints, predictive accuracy, and simulator-verified scientific insights across research-grade multi-disciplinary environments.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Evaluates seven frontier models plus human baselines with rank-correlation statistics, guidance ablations, dual-lens insight analysis, and expert failure audits, though some domains have few tasks and guidance ablations cover only two problems.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear formalization, informative figures, and well-structured progression from quantitative gaps to qualitative expert diagnostics, with candid limitations.
- Value: ⭐⭐⭐⭐⭐ Establishes a durable yardstick for AI scientists beyond numerical optimization and lays the groundwork for RL environments targeting uncertainty reduction and mechanism discovery.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Measuring Combinatorial Creativity in LLMs](measuring_combinatorial_creativity_in_llms.md)
- [\[ICLR 2027\] Measuring Progress in Reasoning Toward Mathematical Discovery with Automatic Verification](measuring_progress_in_reasoning_toward_mathematical_discovery_with_automatic_ver.md)
- [\[ICLR 2027\] ExplorationBench: Measuring AI Systems' Exploration in Verifiable Alien Worlds](explorationbench_measuring_ai_systems_exploration_in_verifiable_alien_worlds.md)
- [\[ICML 2025\] LLM-SRBench: A New Benchmark for Scientific Equation Discovery with LLMs](../../ICML2025/llm_evaluation/llm-srbench_a_new_benchmark_for_scientific_equation_discovery_with_large_languag.md)
- [\[ICLR 2027\] Unsatz: Evaluating Scientific Discovery Without a Given Ansatz](unsatz_evaluating_scientific_discovery_without_a_given_ansatz.md)

</div>

<!-- RELATED:END -->

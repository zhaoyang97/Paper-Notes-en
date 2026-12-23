---
title: >-
  [Paper Note] CausaLab: A Scalable Environment for Interactive Causal Discovery Toward AI Scientists
description: >-
  [ICLR 2027][Causal Inference][Interactive Causal Discovery] A scalable synthetic SCM environment with dual-crystal transfer and trajectory-level DSL auditing that exposes the gap between predictive accuracy and faithful causal mechanism recovery in LLM agents.
tags:
  - ICLR 2027
  - Causal Inference
  - Interactive Causal Discovery
  - Structural Causal Model
  - LLM Agent
date: 2026-12-19
content_hash: a7bb790bf25a4ba7
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/causal_inference/causalab_a_scalable_environment_for_interactive_causal_discovery_toward_ai_scien/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/causal_inference/causalab_a_scalable_environment_for_interactive_causal_discovery_toward_ai_scien/) for clean math rendering, diagrams, and cross-venue search.

# CausaLab: A Scalable Environment for Interactive Causal Discovery Toward AI Scientists

**Conference**: ICLR 2027  
**arXiv**: [2605.26029](https://arxiv.org/abs/2605.26029)  
**OpenReview**: [https://openreview.net/forum?id=9IGzOUlbcS](https://openreview.net/forum?id=9IGzOUlbcS)  
**Code**: [https://github.com/DylanZSZ/CausaLab](https://github.com/DylanZSZ/CausaLab)  
**Area**: Causal Inference  
**Keywords**: interactive causal discovery, structural causal model, shift intervention, LLM agent, mechanism recovery  
**Web**: [https://en.papernotes.org/ICLR2027/causal_inference/causalab_a_scalable_environment_for_interactive_causal_discovery_toward_ai_scien/](https://en.papernotes.org/ICLR2027/causal_inference/causalab_a_scalable_environment_for_interactive_causal_discovery_toward_ai_scien/)  

## TL;DR
CausaLab introduces a scalable synthetic laboratory environment powered by per-episode hidden structural causal models (SCMs) and trajectory-level DSL parsing, revealing a persistent gap between LLM agents' predictive accuracy and their ability to faithfully recover underlying causal mechanisms.

## Background & Motivation
Causal reasoning is foundational to scientific discovery, medicine, and policy because real-world decisions hinge on how systems respond to interventions rather than on passive correlations. However, most existing LLM causal benchmarks—such as CLADDER, CLEAR, and CausalBench—are static evaluations built around textual QA, cause-effect direction classification, or formal queries over pre-specified graphs. These setups leave open the "causal parrot" concern: models can achieve strong scores by retrieving memorized causal facts or exploiting linguistic cues rather than inferring unknown mechanisms from evidence. When scientific questions lie beyond existing human knowledge, retrieval fails, and an AI scientist must instead formulate hypotheses, design experiments, intervene, and revise its theory.

Recent interactive environments (such as DiscoveryWorld, Auto-Bench, and IGDA) move beyond one-shot QA, yet they typically evaluate only a single axis—either final task completion or qualitative DAG recovery. This leaves a critical blind spot: an agent can predict a target correctly via local shortcuts without understanding the full causal structure, or identify plausible parent edges while missing the quantitative equations needed to generalize to a new instance. Moreover, without structured visibility into an agent's intermediate hypotheses, it is difficult to tell whether failures stem from insufficient data or from premature commitment to unverified theories.

To separate predictive success from genuine causal understanding, the authors introduce CausaLab. **Core idea: sample a fresh hidden SCM per episode with a dual-crystal transfer task to block prior-knowledge shortcuts, and pair budgeted shift-style interventions with a parsable per-step DSL so both endpoint task utility and trajectory-level mechanism fidelity are scored independently.**

## Method

### Overall Architecture
Each CausaLab episode frames causal discovery as a mechanism-transfer problem under a hidden SCM. The environment samples a directed acyclic graph (DAG) and structural equations to generate three instances governed by the same mechanism but with distinct base property values: initial measurement records, a manipulator crystal that the agent can actively intervene on within a fixed budget, and a held-out reactor crystal whose non-frequency properties are visible while its target frequency remains hidden. Across an iterative observation-intervention loop, the agent emits a structured DSL record at every step declaring its current causal graph, target equation, and coefficients, and finally predicts the reactor crystal's frequency; evaluation separately scores final prediction accuracy and multi-faceted SCM recovery.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Per-Episode Hidden SCM & Dual-Crystal Transfer<br/>Sample SCM to generate prior records, manipulator & reactor crystals"] --> B["Shift-Style Online Intervention Loop<br/>Shift controllable base term while preserving parent effects"]
    B --> C["Structured Causal-Trajectory DSL & Parsing<br/>Emit hypothesized graph, frequency equation & coefficients per step"]
    C -->|budget remaining & continue| B
    C -->|submit reactor frequency prediction| D["Decoupled Utility & Mechanism-Fidelity Scoring<br/>Score endpoint accuracy separately from graph, root & weight recovery"]
```

### Key Designs

**1. Per-Episode Hidden SCM & Dual-Crystal Transfer: blocking memorized priors and enforcing transferable mechanisms**

To eliminate "causal parrot" shortcuts, CausaLab samples a fresh hidden SCM $\mathcal{M}=(\mathbf{U},\mathbf{V},F,P(\mathbf{U}))$ in every episode rather than drawing from public causal corpora. The endogenous variables $\mathbf{V}=O\cup\{Y\}$ consist of observable crystal properties $O$ and the target $Y=\texttt{frequency}$, scaling across 3 to 7 nodes. Non-root variables are computed in topological order under two structural-equation families—linear and quadratic:

$$X = b + \sum_{p \in \mathrm{pa}(X)} w_p p \quad \text{(linear)}, \qquad X = b + \sum_{p \in \mathrm{pa}(X)} (u_p p^2 + w_p p) \quad \text{(quadratic)}$$

The causal graph, structural equations, and coefficients (including the base term of `frequency`) are shared across the prior records, manipulator crystal, and reactor crystal, while base values of controllable properties differ across instances. Consequently, copying an observed frequency fails; the agent must infer a mechanism that transfers to the reactor crystal's properties. Selected suites also inject an unobserved, uncontrollable exogenous disturbance $H$ that is resampled after each intervention and added as a fixed-weight shift to designated observable variables before propagating downstream, testing whether agents can separate stable causal structure from post-intervention noise.

**2. Shift-Style Online Intervention Loop: realistic laboratory control over controllable subsets**

The agent is given the property names and functional family, receives an initial batch of prior records (2 observations by default in the main suites), and can spend up to $4(k-1)$ interventions on a $k$-node graph over a configured controllable subset $C \subseteq O$ of the manipulator crystal (non-controllable properties and `frequency` cannot be intervened on). Rather than hard $\mathrm{do}(X=v)$ interventions that sever all incoming edges, CausaLab uses shift-style intervention semantics that replace only the base/intercept term of $X \in C$ with $v$ while retaining all incoming parent contributions:

$$X \leftarrow v + \sum_{p \in \mathrm{pa}(X)} w_p p \quad \text{(linear)}, \qquad X \leftarrow v + \sum_{p \in \mathrm{pa}(X)} (u_p p^2 + w_p p) \quad \text{(quadratic)}$$

This mirrors laboratory controls that adjust a controllable baseline while physical upstream dependencies remain active, forcing the agent to track coupled downstream propagation across sequential experiments instead of isolating variables by hard-clamping them.

**3. Structured Causal-Trajectory DSL & Parsing: auditing evolving causal hypotheses step by step**

Endpoint frequency accuracy alone cannot distinguish genuine mechanism discovery from lucky curve fitting. CausaLab therefore introduces a lightweight domain-specific language (DSL) emitted at each step $t$ with five fields: persistent Memory ($M_t$), current evidence Thought ($T_t$), accumulated Past data ($\mathcal{D}_{\leq t}$), current causal Hypothesis ($H_t$), and next planned Experiment ($E_t$).

Only $H_t$ is scored as a formal causal artifact, constrained to a typed schema specifying directed `(parent, child)` edges, a `frequency` structural equation in the declared functional family, and numeric coefficients. A deterministic parser converts each valid $H_t$ into a candidate graph $G_t$ and target mechanism $\hat{f}_t$, yielding an auditable trajectory $\{(G_t, \hat{f}_t)\}_{t=1}^T$; schema violations (such as undeclared properties, non-numeric coefficients, or parent-equation mismatches) trigger up to two repair re-prompts with parser feedback. This explicit trace enables direct auditing of whether an agent's committed hypothesis is even consistent with its own collected data $\mathcal{D}_{\leq T}$.

**4. Decoupled Utility & Mechanism-Fidelity Scoring: separating prediction from causal understanding**

CausaLab scores task utility—exact prediction accuracy on the held-out reactor crystal's frequency—independently from mechanism recovery parsed from $H_t$. Structural recovery is measured via all-edge directed precision/recall/$F_1$, directed structural Hamming distance (SHD, where missing, extra, and reversed edges each count as one error; lower is better), frequency-edge $F_1$, and root-node $F_1$ (distinguishing exogenous roots from mediated nodes). Quantitative recovery is captured by frequency-weight coefficient $F_1$, and on simpler 3–4 node graphs the authors also compute the final interventional Markov equivalence class (IMEC) size to check whether the agent's experiments actually disambiguate the SCM to a singleton.

### A Worked Example
Consider a 4-node linear episode where the agent starts with 2 prior measurement records covering radiation, temperature, conductivity, and resonance frequency. In its first DSL record, the agent summarizes the observations and proposes an initial graph hypothesis (e.g., suspecting radiation affects both temperature and frequency). It then performs a shift-style intervention setting the base term of radiation on the manipulator crystal to a chosen value $v$; the environment retains any upstream parent effects on radiation, recomputes downstream temperature, conductivity, and frequency, and returns the updated reading. By comparing changes before and after the shift, the agent revises its directed edges and linear frequency coefficients in subsequent DSL steps, and finally plugs the reactor crystal's observed non-frequency values into its recovered frequency equation to submit a prediction—scored separately against the ground-truth reactor value and hidden SCM.

## Key Experimental Results

### Main Results
The main 3–7 node evaluation (up to 50 topologies per graph size, temperature 0.1, mixed regime with 2 initial observations and $4(k-1)$ intervention budget) compares four closed- and open-weight models across thinking and non-thinking modes (Appendix Table 7):

| Model | 3-node Acc / All-edge $F_1$ / SHD↓ | 4-node Acc / All-edge $F_1$ / SHD↓ | 5-node Acc / All-edge $F_1$ / SHD↓ | 6-node Acc / All-edge $F_1$ / SHD↓ | 7-node Acc / All-edge $F_1$ / SHD↓ |
|-------|------------------------------------|------------------------------------|------------------------------------|------------------------------------|------------------------------------|
| GPT-5.2-high | 100.0% / 1.000 / 0.000 | 94.0% / 0.963 / 0.391 | 92.0% / 0.913 / 1.319 | 80.0% / 0.838 / 2.660 | 64.0% / 0.745 / 4.761 |
| GPT-5-mini | 90.0% / 0.889 / 0.458 | 48.0% / 0.793 / 1.766 | 18.0% / 0.697 / 3.543 | 24.0% / 0.628 / 5.490 | 16.0% / 0.519 / 7.511 |
| Qwen3.5-Thinking | 95.9% / 0.796 / 0.898 | 52.0% / 0.599 / 3.180 | 36.0% / 0.578 / 5.040 | 34.0% / 0.475 / 6.620 | 36.0% / 0.388 / 9.080 |
| Qwen3.5-Non-thinking | 72.0% / 0.761 / 1.060 | 52.0% / 0.539 / 3.520 | 22.0% / 0.570 / 4.840 | 20.0% / 0.430 / 7.620 | 22.0% / 0.331 / 10.800 |

### Ablation Study
The table below consolidates key controlled ablations covering interaction-regime scaling (GPT-5.2-high, 6-node, Table 12), functional complexity, offline golden intervention traces, target outgoing edges, and consistency verification (GPT-5-mini, 4-node, Tables 3/5/6 and §5.5):

| Config | Task Acc. | All-edge $F_1$ | Freq-weight $F_1$ | Note |
|--------|-----------|----------------|-------------------|------|
| GPT-5.2-high 6-node: Pure obs. (`20o0i`) | 92.0% | 0.471 | 1.000 | High prediction accuracy, but all-edge recall is only 0.316 |
| GPT-5.2-high 6-node: Pure int. (`0o20i`) | 82.0% | 0.311 | 0.385 | Weak on both axes without observations to narrow hypotheses |
| GPT-5.2-high 6-node: Mixed (`5o20i`) | 80.0% | 0.799 | 0.959 | Best balance of task accuracy and graph fidelity (Root $F_1$ 0.767) |
| GPT-5-mini 4-node: Linear baseline | 48.0% | 0.793 | 0.589 | Standard 4-node mixed baseline (Root $F_1$ 0.559) |
| GPT-5-mini 4-node: Hard-quadratic (`quad-hard`) | 24.0% | 0.736 | 0.251 | Root $F_1$ rises to 0.829, yet quantitative weights collapse |
| GPT-5-mini 4-node: Target outgoing (`FreqParent`) | 56.0% | 0.606 | 0.451 | Fewer incoming target edges aid prediction but hurt global graph $F_1$ |
| GPT-5-mini 4-node: Offline Golden traces (`Golden`) | 90.0% | 0.728 | 0.644 | Low-MEC offline traces boost prediction but lower all-edge $F_1$ |
| GPT-5-mini 4-node: + Single verification step | 60.0% | — | — | Checking $H_T$ against $\mathcal{D}_{\leq T}$ before committing adds +12% |

### Key Findings
- **Prediction accuracy and mechanism fidelity systematically diverge**: Under pure observation on 6-node graphs, GPT-5.2-high reaches 92% accuracy with only 0.471 all-edge $F_1$. In hidden-noise controls (Table 4), off-target disturbances leave GPT-5-mini accuracy near baseline (40%–54%) while cutting all-edge $F_1$ from 0.793 to 0.614–0.698; when noise perturbs `frequency` directly, accuracy collapses to 26%–40%, exposing reliance on fragile local target fitting.
- **Observation-conditioned online intervention outperforms pure and offline regimes**: Pure intervention struggles before observations narrow the hypothesis space, whereas mixed interaction lifts GPT-5.2-high's 6-node all-edge $F_1$ from 0.471 to 0.799. Crucially, injecting offline low-MEC "Golden" intervention chains raises GPT-5-mini accuracy from 48%/24% to 90%/44% on 4-/6-node graphs but degrades all-edge $F_1$ from 0.793/0.628 to 0.728/0.574—showing that offline traces behave like stronger observations rather than replacing active experimental choice.
- **Model scale and thinking traces pay off unevenly**: GPT-5.2-high achieves the highest accuracy and lowest directed SHD at every graph size, yet still drops to 64% accuracy and 4.761 SHD at 7 nodes, with its gains over GPT-5-mini concentrated in accuracy and frequency-weight $F_1$ while root-node gains vanish at 6–7 nodes. Enabling thinking on Qwen3.5 improves all-edge $F_1$ across all sizes and lowers SHD at four sizes, though its SHD still grows faster than GPT models as graphs scale.
- **Premature commitment—not budget exhaustion—drives many failures**: Across 4- and 5-node suites, both successful and failed runs leave roughly half of their intervention budget unused, and even on 3–4 node graphs GPT-5.2-high ends with mean IMEC of 1.480 and 3.620 (failing to narrow to a singleton SCM). DSL trajectories reveal that failed runs commit to hypotheses $H_T$ that contradict their own collected data $\mathcal{D}_{\leq T}$; a single explicit consistency check before committing lifts 4-node accuracy from 48% to 60%.

## Highlights & Insights
- **Dual-crystal transfer plus parsable DSL neatly closes evaluation loopholes**: Sharing an episode-specific SCM across distinct manipulator and reactor crystals prevents lookup or memorization shortcuts, while per-step DSL parsing turns opaque agent reasoning into an auditable sequence of graphs and equations.
- **Counterintuitive separation between intervention data and intervention choice**: Showing that injected "Golden" low-MEC traces sharply boost endpoint accuracy while hurting full-graph recovery demonstrates that actively designing experiments provides structural signal that passive consumption of optimal traces does not replicate.
- **Cheap test-time consistency verification is broadly transferable**: Requiring an agent to check its explicit hypothesis against its own interaction log $\mathcal{D}_{\leq T}$ before terminating is a training-free mitigation for overconfident early stopping that readily transfers to scientific discovery, symbolic regression, and iterative debugging agents.

## Limitations & Future Work
- **Narrow synthetic scope**: As the authors acknowledge, CausaLab currently covers 3–7 node synthetic SCMs with mostly linear mechanisms and one hard-quadratic family, omitting richer nonlinear dynamics, larger variable counts, temporal/cyclic structure, and realistic measurement processes.
- **Limited agent and intervention diversity**: The benchmark evaluates four model variants at a fixed temperature (0.1) under shift-style interventions only, without testing hybrid tool-using agents equipped with external statistical or causal-discovery solvers (e.g., Python regression or constraint-based libraries).
- **Concrete next steps**: Extending the environment to larger graphs, mixed hard/soft interventions, and richer functional families—and turning the single verification check into a closed-loop disambiguation trigger whenever $H_t$ conflicts with $\mathcal{D}_{\leq t}$ or IMEC $>1$—are direct paths forward.

## Related Work & Insights
- **vs Auto-Bench (Chen et al., 2025)**: Auto-Bench also evaluates LLM agents on interactive hidden-DAG discovery in scientific and social environments, but focuses primarily on qualitative graph recovery; CausaLab adds cross-instance quantitative mechanism transfer (manipulator to reactor crystal) and per-step DSL equation auditing, directly exposing prediction-versus-mechanism divergence.
- **vs Static Causal Benchmarks (CLADDER / CLEAR / CausalBench)**: Static benchmarks supply variables, graphs, or narratives upfront and remain vulnerable to pretraining memorization ("causal parrots"); CausaLab samples a fresh hidden SCM per episode and requires budgeted online interventions to uncover unknown regularities.
- **vs DiscoveryWorld (Jansen et al., 2024)**: CausaLab builds its embodied interface on DiscoveryWorld, but distills the setting into a controlled SCM generator with shift-style interventions and trajectory-level hypothesis scoring, enabling fine-grained causal diagnostics that open-ended virtual worlds do not easily isolate.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly combines per-episode hidden SCM transfer, shift-style interventions, and trajectory-level DSL auditing to address key gaps in static causal benchmarks.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 3–7 node scaling, closed/open and thinking models, perturbation/nonlinear/Golden controls, and early-commitment diagnostics.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous formulation, clear organization, well-matched figures and appendix tables, and appropriately calibrated claims.
- Value: ⭐⭐⭐⭐⭐ Provides a practical, scalable testbed for interactive causal-discovery agents and pinpoints prediction-mechanism decoupling and premature commitment as primary bottlenecks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] CauTion: Knowing When to Trust LLMs for Ensemble Causal Discovery](caution_knowing_when_to_trust_llms_for_ensemble_causal_discovery.md)
- [\[ICLR 2027\] Discrete Score Matching Enables Causal Discovery from Count Data](discrete_score_matching_enables_causal_discovery_from_count_data.md)
- [\[ICML 2026\] Toward Scalable and Valid Conditional Independence Testing with Spectral Representations](../../ICML2026/causal_inference/toward_scalable_and_valid_conditional_independence_testing_with_spectral_represe.md)
- [\[NeurIPS 2026\] Offloading Score: Measuring AI Reliance through Counterfactual Workflows](../../NeurIPS2026/causal_inference/offloading_score_measuring_ai_reliance_through_counterfactual_workflows.md)
- [\[ICLR 2026\] Modeling Interference for Treatment Effect Estimation in Network Dynamic Environment](../../ICLR2026/causal_inference/modeling_interference_for_treatment_effect_estimation_in_network_dynamic_environ.md)

</div>

<!-- RELATED:END -->

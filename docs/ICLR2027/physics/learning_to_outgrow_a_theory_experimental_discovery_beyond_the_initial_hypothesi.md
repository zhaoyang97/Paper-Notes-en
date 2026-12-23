---
title: >-
  [Paper Note] Learning to Outgrow a Theory: Experimental Discovery Beyond the Initial Hypothesis Space
description: >-
  [ICLR 2027][Physics & Scientific Computing][Model-Class Revision] Joint edit-experiment policy with class-level distinguishability and anytime-valid sequential evidence reaches 89.5% exact recovery and 88.0% open-set insufficiency detection.
tags:
  - ICLR 2027
  - Physics & Scientific Computing
  - Scientific Discovery
  - Experimental Design
  - Model-Class Revision
date: 2026-12-19
content_hash: 71a32db2f5de1e8f
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/learning_to_outgrow_a_theory_experimental_discovery_beyond_the_initial_hypothesi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/learning_to_outgrow_a_theory_experimental_discovery_beyond_the_initial_hypothesi/) for clean math rendering, diagrams, and cross-venue search.

# Learning to Outgrow a Theory: Experimental Discovery Beyond the Initial Hypothesis Space

**Conference**: ICLR 2027  
**arXiv**: [2610.07627](https://arxiv.org/abs/2610.07627)  
**OpenReview**: [https://openreview.net/forum?id=Dtt178l9kS](https://openreview.net/forum?id=Dtt178l9kS)  
**Area**: Physics & Scientific Computing  
**Keywords**: Automated Scientific Discovery, Model-Class Revision, Joint Experimental Design, Anytime-Valid Testing, Dynamical System Identification  
**Web**: [https://en.papernotes.org/ICLR2027/physics/learning_to_outgrow_a_theory_experimental_discovery_beyond_the_initial_hypothesi/](https://en.papernotes.org/ICLR2027/physics/learning_to_outgrow_a_theory_experimental_discovery_beyond_the_initial_hypothesi/)  

## TL;DR
This paper introduces experimental model-class revision for shared structural misspecification by coupling a learned joint edit-experiment policy, a shared-parameter class-level distinguishability score, and anytime-valid sequential evidence, achieving 89.5% exact recovery across 400 held-out dynamical environments under a 32-experiment budget (+10.0 pp over the strongest matched baseline) and 88.0% open-set library-insufficiency detection.

## Background & Motivation
Closed-loop automated scientific discovery systems such as LLM-ACES, ATLAS, AutoDiscovery, and LLM-AutoSciLab increasingly integrate hypothesis generation, parameter fitting, and adaptive experimentation. Yet most of these systems rely on an implicit assumption that the current hypothesis space is already expressive enough, so informative experiments can be chosen by maximizing disagreement among existing candidates or information gain about within-class parameters. When all candidate models omit the same underlying mechanism—a regime termed shared structural misspecification—this assumption breaks down.

Under shared structural misspecification, candidates with different parameters or algebraic forms can still produce nearly identical predictions on local observations because they inherit the same structural omission. Consequently, low candidate disagreement does not imply that any candidate is correct; it can instead mask a systematic failure of the entire model class. The authors formalize this blind spot with a two-experiment Gaussian counterexample showing that a greedy within-class information-gain policy repeatedly queries the experiment where parameter uncertainty exists while assigning zero information gain to the experiment that actually exposes the omitted mechanism.

Scientific discovery therefore cannot be reduced to selecting the best candidate inside a static hypothesis space; it must also decide when to revise the hypothesis space itself and where to intervene to test whether a revision is necessary. **Core idea: formulate hypothesis-space revision and diagnostic experiment selection as a single joint sequential decision problem, scoring edit-experiment pairs via a shared-parameter class-level distinguishability objective and gating structural revision or library-insufficiency abstention with anytime-valid sequential evidence.**

## Method

### Overall Architecture
The paper casts scientific discovery as sequential inference over revisable model classes with separate accounting for real experiment cost, structural search cost, and parameter-fitting cost. At each round, the system maintains the current model class, collected observations, tested edits, and remaining budget. A joint policy proposes typed structural edits paired with candidate experiments, ranks pairs using a shared-parameter class-level distinguishability score, and executes the selected experiment in the environment. The resulting observation updates an anytime-valid sequential evidence statistic for the current class: if the statistic stays below its boundary, fitting continues in the current class; once it crosses the boundary, the system either transitions to a supported revised class or reports library insufficiency if no admissible edit is supported.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current State<br/>Class + Data + Budget"] --> B["Typed Structural Edits & Joint Proposal<br/>Propose edit-experiment pairs"]
    B --> C["Shared-Parameter Class Distinguishability<br/>Rank pairs and execute experiment"]
    C --> D["Anytime-Valid Sequential Class Evidence<br/>Update current-class test statistic"]
    D -->|Below threshold| A
    D -->|Rejected + supported edit| E["Revise Model Class<br/>Start next evidence stage"]
    D -->|Rejected + no supported edit| F["Report Library Insufficiency"]
    E --> A
```

### Key Designs

**1. Typed Structural Edits & Joint Proposal: coupling what to change with where to test**

Selecting structural edits and experiments independently often wastes budget on edits that cannot be separated in the sampled regime or experiments that fail to test candidate mechanisms. To address this, the framework defines an executable typed edit grammar for dynamical systems spanning six primitive families—polynomial interactions, rational/Hill saturation, external forcing, temporal/history dependence, a bounded auxiliary state extension, and observation-map transformations—allowing compositions of up to three compatible edits under a program-length budget alongside cross-family distractors and a no-edit action.

Conditioned on the current discovery state, the policy directly proposes legal edit-experiment pairs rather than decoupling hypothesis search from experimental design. Each edit serves as a counterfactual explanation for the current residual pattern, while each experiment is valued specifically by its ability to separate that structural alternative from the current class.

**2. Shared-Parameter Class Distinguishability: blocking per-experiment refit blind spots**

Even with joint proposals, evaluating experiments by allowing the current model class to refit its parameters separately for each experiment can absorb structural discrepancies and make genuinely diagnostic interventions appear uninformative. The method instead scores each candidate pair using a shared-parameter class-level distinguishability objective over a design distribution: given the normalized predictive density induced by a candidate edit from current data, a single shared parameter vector of the current class must explain all experiments in the design simultaneously:

$$\widehat{J}_t(m, w_{t,e}) = \inf_{\theta \in \Theta_{g_t}} \sum_{e' \in \mathcal{A}} w_{t,e}(e') \, D_{\mathrm{KL}}\!\left(q_{m,t}(\cdot \mid e') \,\|\, P_{g_t,\theta}(\cdot \mid e')\right)$$

A high score therefore isolates cross-regime discrepancies that cannot be removed by experiment-wise parameter refitting. Candidate pairs are ranked by combining this distinguishability score with structural complexity, predictive calibration, and execution cost, while a fixed 0.10 exploration weight maintains coverage of the legal experiment domain.

**3. Anytime-Valid Sequential Class Evidence: valid adaptive falsification and open-set abstention**

Triggering model-class changes directly from proposal scores or residual heuristics invites false revisions under adaptive sampling. The framework separates experiment proposal from revision gating: within stage $j$, the current class $g_j$ is held fixed, and both the experiment and a normalized alternative predictive density are committed before observing the outcome. After $n$ observations, sequential evidence is computed via a universal-inference likelihood ratio with one shared parameter fit in the denominator:

$$E_{j,n} = \frac{\prod_{s=1}^{n} q_{j,s}(Y_{j,s} \mid e_{j,s}, \mathcal{F}_{j,s-1})}{\sup_{\theta \in \Theta_{g_j}} \prod_{s=1}^{n} p_{g_j,\theta}(Y_{j,s} \mid e_{j,s}, \mathcal{F}_{j,s-1})}$$

Using stage-wise error allocations $\alpha_j = \alpha / [j(j+1)]$ (global $\alpha = 0.05$), the class is rejected when $E_{j,n} \ge 1/\alpha_j$. Via a nonnegative supermartingale and Ville's inequality, the probability of falsely rejecting any correctly specified stage is bounded by $\sum_j \alpha_j \le \alpha$ even under fully adaptive experiment and density choices. After revision, the new class may refit all historical data, whereas its own evidence process starts anew once fixed; if the current class is rejected and no admissible edit achieves post-revision support, the system outputs library insufficiency.

### A Worked Example
In the paper's representative saturation task, the initial linear class and the true saturating dynamics closely agree within the local data regime. Recognizing high class-level distinguishability for a saturation edit under extrapolation, the joint policy selects an intervention $2.6\times$ beyond the local boundary. Sequential evidence crosses the stage-1 threshold $\log(1/\alpha_1) = \log 40$ at round 5, activating the saturation revision, after which the revised class accurately predicts an independent held-out trajectory.

### Loss & Training
Policy learning uses two stages on training environments with known generative mechanisms and potentially incomplete initial classes. First, teacher search ranks full trajectories by independent predictive accuracy, structural complexity, and discovery cost to provide supervised initialization. Second, return optimization directly updates the policy parameters via:

$$\max_{\phi} \; \mathbb{E}_{\mathcal{T},\, \tau \sim \pi_{\phi}}\!\left[-\mathcal{L}_{\mathrm{pred}}(\hat{g}_{\tau}; \mathcal{D}_{\mathcal{T}}^{\mathrm{eval}}) - \beta C_{\mathrm{str}}(\hat{g}_{\tau}) - \lambda C_{\mathrm{total}}(\tau)\right]$$

where $C_{\mathrm{total}} = \sum_t c_{\mathrm{exp}}(e_t) + \lambda_{\mathrm{gen}} C_{\mathrm{gen}} + \lambda_{\mathrm{fit}} C_{\mathrm{fit}}$ accounts for executed experiments, structural proposals, and candidate fitting, and evaluation observations are sampled independently after each trajectory. In the canonical protocol, each round considers 16 candidate edits, scores 32 candidate experiments per edit, retains 32 joint pairs, and evaluates across 3 training seeds with 10,000 environment-level paired bootstrap resamples.

## Key Experimental Results

### Main Results
Comparison on 400 held-out controlled dynamical environments across six mechanism families at the canonical real-experiment budget $B=32$:

| Method | Exact Recovery (%) | OOD NMSE | Exp. Used | Candidate Fits | Fit GPU h / Env. |
|--------|--------------------|----------|-----------|----------------|------------------|
| Space-filling | 47.00 | 0.0940 | 30.9 | 38 | 0.18 |
| Candidate disagreement | 57.75 | 0.0730 | 28.7 | 41 | 0.26 |
| Residual-triggered | 62.00 | 0.0580 | 25.1 | 45 | 0.29 |
| LLM-ACES | 73.50 | 0.0280 | 24.9 | 168 | 0.78 |
| LLM-AutoSciLab | 76.25 | 0.0240 | 23.8 | 76 | 0.51 |
| Expanded operator library | 77.00 | 0.0300 | 26.8 | 422 | 2.35 |
| Falsification + independent | 79.50 | 0.0200 | 21.6 | 68 | 0.48 |
| **Joint edit–experiment (Ours)** | **89.50** | **0.0118** | **18.7** | **46** | **0.42** |

Transfer gains persist on external benchmarks: on 63 ODEBench systems, exact revision improves from 57.1% for Falsification + independent to 69.8%; on 60 ODEBase systems, it improves from 60.0% to 73.3% (both show 9 ours-only vs. 1 baseline-only successes, exact McNemar $p=0.0215$). On DiscoverPhysics (55 matched trials across 11 worlds), pass count rises from 34/55 to 42/55 and geometric-mean NMSE drops from 0.0420 to 0.0270, with lower error in all 11 worlds.

### Ablation Study
Component ablations at $B=32$, with unnecessary revision rate measured on the sufficient-class diagnostic set:

| Config | Exact Recovery (%) | OOD NMSE | Exp. Used | Unneeded Revision (%) |
|--------|--------------------|----------|-----------|-----------------------|
| Full joint policy | 89.5 | 0.0118 | 18.7 | 1.9 |
| Independent edit / experiment | 79.5 | 0.0200 | 21.6 | 2.2 |
| Score only | 82.8 | 0.0184 | 21.3 | 2.1 |
| No edit reranking | 83.3 | 0.0176 | 22.2 | 2.4 |
| Per-experiment refit in $\widehat{J}$ | 70.5 | 0.0335 | 24.7 | 2.0 |
| Residual trigger | 62.0 | 0.0580 | 25.1 | 6.8 |
| Uncalibrated predictive density | 85.0 | 0.0159 | 20.5 | 5.9 |
| No policy training | 78.8 | 0.0227 | 23.0 | 2.5 |

### Key Findings
- **Shared-parameter scoring and sequential gating drive the largest gains**: Replacing the shared-parameter objective in $\widehat{J}$ with per-experiment refitting drops exact recovery by 19.0 pp (89.5% to 70.5%), while replacing sequential class evidence with a residual trigger drops recovery to 62.0% and raises unnecessary revision from 1.9% to 6.8%. Decoupling edit and experiment selection or removing policy training each costs roughly 10 pp.
- **Superior sample and compute efficiency on the Pareto frontier**: At $B=32$, the joint policy (89.5%) already outperforms Falsification + independent at double the budget $B=64$ (87.5%). Relative to the expanded operator library (422 fits, 2.35 GPU h), it achieves +12.5 pp higher recovery using roughly one-ninth as many candidate fits (46) and less than one-fifth the fitting GPU time (0.42 h).
- **Strong transfer under shifts and open-set reliability**: Across unseen primitive combinations (84.0%), a held-out but expressible primitive (79.2%), parameter extrapolation (80.5%), and shifted experiment costs (82.0%), the joint policy leads the strongest baseline by 11.2–12.5 pp. On 200 mechanisms excluded from the edit grammar (discontinuous switching, distributed-delay kernels, fractional-order memory, hysteretic transitions), it rejects the current class in 92.5% of cases and detects library insufficiency in 88.0% (+18.0 pp over independent selection) with only 5.5% false support.
- **Largest margins on temporally and observationally mediated omissions**: Gains hold across all six families (+7.5 to +14.0 pp), peaking on history dependence (+12.0 pp) and observation-map changes (+14.0 pp). Under observation-interface degradation from local responses to delayed trajectories, first valid rejection shifts from 6.8 to 10.8 experiments, showing that indirect measurements primarily slow falsifiability before class rejection.

## Highlights & Insights
- **Turning cross-regime parameter incompatibility into an actionable design criterion**: The analytical two-experiment calibration $J(w) = 2w(1-w)$ demonstrates that mixing two individually uninformative designs yields maximal class separation, clarifying why regime selection dominates denser measurement inside a fixed regime (where gains saturate beyond 64 observations per experiment).
- **Clean separation between aggressive adaptive search and valid statistical gating**: The policy can aggressively adapt proposals using all past data while the universal-inference supermartingale preserves anytime-valid type-I error control, a reusable pattern for adaptive scientific experimentation and online model monitoring.
- **Treating library insufficiency as a first-class discovery outcome**: Rather than forcing an overparameterized proxy when the true mechanism lies outside the grammar, the same class-level evidence routes unsupported rejections to clean abstention, sharply lowering false-support rates.

## Limitations & Future Work
- **Dependence on an explicit edit grammar and executable intervention interface**: Although the system detects when the grammar is insufficient, it cannot synthesize unrestricted new representations outside the grammar, so exact recovery remains bounded by library expressivity.
- **Syntactic ambiguity under observational equivalence**: When multiple symbolic classes induce identical observable distributions under the available experiments, exact syntax recovery drops from 91% to 34% as equivalence classes grow (even though equivalence-class coverage remains 94%–96%), requiring richer interventions or structural priors to break ties.
- **Scope limited to repeatable dynamical-system benchmarks**: Scaling joint edit-experiment search to high-dimensional PDE simulators, strongly partially observed environments, and costly or irreversible real-world experiments will require richer proposal spaces and more scalable fitting surrogates.

## Related Work & Insights
- **vs LLM-ACES / LLM-AutoSciLab**: These LLM-driven discovery loops rely on residual cues or heuristic operator search without shared-parameter class-level distinguishability or anytime-valid class gating; consequently they require more candidate fits (76–168 vs. 46), achieve lower exact recovery (73.5%–76.25% vs. 89.5%), and suffer higher open-set false support (26.0% for LLM-ACES vs. 5.5%).
- **vs Falsification + independent**: Sharing the exact same anytime-valid class test, this matched baseline isolates the value of edit-experiment coupling: decoupling proposals costs 10.0 pp in exact recovery, consumes more experiments and fits, and widens the gap between class rejection and correct insufficiency detection from 4.5 pp to 18.0 pp.
- **vs Expanded operator library**: Front-loading a large fixed library reaches 77.0% recovery at the cost of 422 candidate fits and 2.35 GPU h per environment, showing that evidence-driven model-class revision dominates brute-force library expansion in both accuracy and compute.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Clearly identifies the shared structural misspecification blind spot and unifies joint edit-experiment selection, shared-parameter distinguishability, and anytime-valid sequential evidence.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation spanning 400 controlled environments, five shift regimes, 200 open-set diagnostics, eight ablations, multi-seed and numerical checks, plus ODEBench, ODEBase, and DiscoverPhysics.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp progression from theoretical counterexample and martingale proof to empirical validation, with strong internal consistency across main text and appendix.
- Value: ⭐⭐⭐⭐⭐ Provides a statistically grounded, sample- and compute-efficient blueprint for closed-loop automated scientific discovery beyond fixed hypothesis spaces.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Scaling Density Functional Theory with Gaussian Splatting](scaling_density_functional_theory_with_gaussian_splatting.md)
- [\[NeurIPS 2025\] Transfer Learning Beyond the Standard Model](../../NeurIPS2025/physics/transfer_learning_beyond_the_standard_model.md)
- [\[CVPR 2025\] Learning Phase Distortion with Selective State Space Models for Video Turbulence Mitigation](../../CVPR2025/physics/learning_phase_distortion_with_selective_state_space_models_for_video_turbulence.md)
- [\[ICLR 2027\] VESPER: Online Learning of Free Energies with a Multi-Tempered Variational Objective](vesper_online_learning_of_free_energies_with_a_multi-tempered_variational_object.md)
- [\[ICLR 2026\] GenSR: Symbolic Regression based on Equation Generative Space](../../ICLR2026/physics/gensr_symbolic_regression_based_on_equation_generative_space.md)

</div>

<!-- RELATED:END -->

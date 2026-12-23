---
date: 2026-10-29
content_hash: 81e6a4e7fde2aeda
description: '[NeurIPS 2026][Reasoning][latent-space reasoning] Through a mechanistic
  analysis of latent-space trajectories in Hierarchical Reasoning Models (HRM), this
  paper reveals that HRM operates by "guessing" fixed points rather than continuous
  reasoning, and introduces data mixing, input perturbations, and model bootstrapping
  to elevate Sudoku-Extreme accuracy from 55.0% to 96.9%.'
tags:
- NeurIPS 2026
- Reasoning
- latent-space reasoning
- mechanistic interpretability
- fixed point property
- spurious attractors
- inference-time scaling
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/are_your_reasoning_models_reasoning_or_guessing_a_mechanistic_analysis_of_hierar/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/are_your_reasoning_models_reasoning_or_guessing_a_mechanistic_analysis_of_hierar/) for clean math rendering, diagrams, and cross-venue search.

# Are Your Reasoning Models Reasoning or Guessing? A Mechanistic Analysis of Hierarchical Reasoning Models

**Conference**: NeurIPS 2026  
**arXiv**: [2601.10679](https://arxiv.org/abs/2601.10679)  
**OpenReview**: [https://openreview.net/forum?id=GL0HgZuYCW](https://openreview.net/forum?id=GL0HgZuYCW)  
**Code**: [https://github.com/renrua52/hrm-mechanistic-analysis](https://github.com/renrua52/hrm-mechanistic-analysis)  
**Area**: Reasoning  
**Keywords**: latent-space reasoning, mechanistic interpretability, fixed point property, spurious attractors, inference-time scaling  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/are_your_reasoning_models_reasoning_or_guessing_a_mechanistic_analysis_of_hierar/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/are_your_reasoning_models_reasoning_or_guessing_a_mechanistic_analysis_of_hierar/)  

## TL;DR
Through a mechanistic analysis of latent-space trajectories in Hierarchical Reasoning Models (HRM), this paper reveals that HRM operates by "guessing" fixed points rather than continuous reasoning, and introduces data mixing, input perturbations, and model bootstrapping to elevate Sudoku-Extreme accuracy from 55.0% to 96.9%.

## Background & Motivation
Reasoning models scaled via chain-of-thought (CoT) prompting or reinforcement learning operate on explicit discrete token generations. However, recent empirical evaluations demonstrate that state-of-the-art token-level reasoners completely fail on complex combinatorial tasks, scoring 0% success rates on hard Sudoku and maze benchmarks. As an emerging paradigm for reasoning depth scaling, continuous latent-space architectures like the Hierarchical Reasoning Model (HRM) recurrently iterate an internal transformation module across multiple segments. By decoupling reasoning depth from parameter count, HRM achieves a remarkable 55% accuracy on Sudoku-Extreme, dramatically surpassing conventional language models.

Despite its empirical success, the internal mechanics governing how HRM navigates its latent representations have remained largely uninspected. Prior work implicitly assumed that recursive latent steps emulate human System-2 deliberate reasoning by gradually refining intermediate representations toward a target solution. Crucially, the mathematical foundation underpinning one-step gradient training relies heavily on the "fixed point property"—the assumption that once a correct latent state is identified, subsequent recursive segments remain stationary. Yet, probing experiments reveal that HRM can catastrophically fail on trivial puzzles missing only a single token, unmasking a stark contradiction between foundational theory and empirical behavior.

The paper investigates these anomalies by projecting latent trajectories onto principal component planes to track the geometry of reasoning dynamics. **Core idea: HRM does not perform cumulative deduction but discretely "guesses" candidate fixed points, where performance is bottlenecks by fixed-point instability on simple states and confinement within spurious local-minimum attractors; scaling the quality and diversity of guesses via multi-difficulty data mixing, input permutations, and parameter bootstrapping systematically bypasses these latent traps.**

## Method

### Overall Architecture
In HRM, an input puzzle $x$ is embedded into $\tilde{x} = f_I(x; \theta_I)$, and a latent state $z^i$ (initialized to a fixed deterministic vector $z^0$) is recursively transformed across $M$ segments via $z^{i+1} = \mathcal{F}(z^i, \tilde{x}; \theta)$. To enable depth scaling without incurring the $\Theta(T^2)$ memory cost of full backpropagation through time (BPTT), a one-step gradient truncation is applied by detaching $z^i$ at each segment. The terminal latent state yields predictions $\hat{y} = f_O(z^M; \theta_O)$, and an adaptive computation time (ACT) mechanism determines whether to halt early.

Augmented HRM establishes a comprehensive framework to regularize training and multiply inference explorations. It introduces training-time Data Mixing to enforce fixed-point convergence, alongside inference-time Token Relabeling and Model Bootstrapping to diversify deterministic search paths, resolving valid solutions via majority voting over halted trajectories.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input puzzle x"] --> Aug["Data Mixing Augmentation<br/>synthesize varied-difficulty samples"]
    Aug --> Train["One-Step Gradient Training<br/>decoupled optimization of ℱ(z, x)"]
    Train --> Infer["Inference Perturbation Ensemble"]
    Infer --> Relabel["Input-Space Permutation<br/>token relabeling preserves puzzle topology"]
    Infer --> Bootstrap["Parameter-Space Bootstrapping<br/>checkpoint ensemble from later training"]
    Relabel & Bootstrap --> Seg["Recursive Latent Evolution<br/>surmount energy barriers & false attractors"]
    Seg --> Halt{"ACT Halting Check<br/>converged within depth limit?"}
    Halt -->|Converged| Vote["Majority Voting across valid paths"]
    Halt -->|Diverged| Drop["Discard unhalted runs"]
    Vote --> Out["Final Prediction y_hat"]
```

### Key Designs

**1. Data Mixing Augmentation: Restoring Fixed Point Stability and Trajectory Symmetry**
Under one-step gradient optimization, all recurrent segments are supervised independently to map inputs directly to clean solutions. Because training data consists solely of extreme-difficulty puzzles, the network is trained exclusively to bridge maximal noise to ground truth, completely bypassing intermediate simpler states. Consequently, when presented with near-complete puzzles (e.g., masking only a single token), the model fails to preserve the fixed point $z^* = \mathcal{F}(z^*, \tilde{x}; \theta)$, drifting into erroneous outputs in over 25% of cases. To establish an explicit curriculum for stability, this design augments every training sample with a simplified replica by unmasking a random proportion of hidden tokens. Training on this mixed distribution explicitly teaches the network to maintain invariant representations once near a valid solution. Data mixing boosts baseline test accuracy from 55.0% to 59.9%, completely eradicates simple-puzzle collapse, and induces symmetric, generalizable trajectories across topologically equivalent inputs.

**2. Latent Dynamics Diagnostics: Grokking and False Attractor Confinement**
Analyzing sample-level error trajectories refutes the hypothesis that recursive computation accumulates progressive, incremental refinements. Instead, single-sample loss curves exhibit distinct "grokking" dynamics: the error hovers at an elevated plateau for numerous segments before plunging to zero in a single transition. By inspecting latent trajectories projected onto the leading two principal components, the authors categorize reasoning patterns into four distinct regimes: trivial success (rapid convergence near the true solution), non-trivial success (lingering near an intermediate point followed by an orthogonal jump to the target), trivial failure (unstructured wandering or oscillation), and non-trivial failure (permanent entrapment within a false fixed point with high prediction error). This confirms that HRM predominantly "guesses" an initial attractor and either escapes it or remains trapped.

**3. Conflict Energy Formulation: Characterizing Spurious Local Minima**
To explain why HRM lacks an intrinsic incentive to abandon incorrect fixed points without external assistance, the authors formulate a label-agnostic constraint violation energy metric $\mathcal{E}(\hat{y})$. Evaluating an output $\hat{y}$ without access to ground truth, $\mathcal{E}$ sums the excess frequency penalties of each digit $d \in \{1,\dots,9\}$ across all rows $r(\hat{y})$, columns $c(\hat{y})$, and $3 \times 3$ subgrids $b(\hat{y})$:
$$\mathcal{E}(\hat{y}) = \sum_{u \in \{r(\hat{y}), c(\hat{y}), b(\hat{y})\}} \sum_{d=1}^{9} \operatorname{ReLU}\bigl(\operatorname{count}(d, u) - 1\bigr)$$
Mapping this landscape across the principal plane between rival attractors demonstrates that spurious fixed points constitute shallow local minima of $\mathcal{E}$. A non-monotonic energy barrier separates the misleading attractor from the global minimum, explaining why localized gradient-like contraction operators cannot autonomously transition to the true solution.

**4. Scaling Guess Attempts: Input Permutations and Model Bootstrapping**
Directly injecting unstructured Gaussian noise into the latent state $z$ disrupts high-dimensional hidden coherence and degrades model behavior. To scale the number of exploratory guesses non-destructively, the framework leverages two orthogonal indirect perturbations: input perturbation via Token Relabeling and parameter perturbation via Model Bootstrapping. Token relabeling exploits the fact that embedding networks assign distinct vectors to individual digit tokens without permutation equivariance, allowing isomorphic symbol permutations to initiate entirely distinct deterministic search trajectories. Model bootstrapping gathers an ensemble of 10 checkpoints separated by 1,000 optimization steps from the latter half of the same training run. Across parallel inference runs, paths that fail to trigger ACT halting are discarded, and a majority vote is taken among the converged runs to achieve robust inference scaling.

### Loss & Training
The architecture is trained using deep supervision with one-step gradient detachment. For each segment $i \in \{1, \dots, M\}$, output predictions $\hat{y}^i = f_O(z^i, \tilde{x}; \theta_O)$ incur standard cross-entropy loss $L^i = l(\hat{y}^i, y)$. Gradients $\partial L^i / \partial \theta$ are computed strictly with respect to segment $i$, isolating segments and ensuring that computational complexity scales as $\Theta(T)$ rather than $\Theta(T^2)$. With data mixing enabled, extreme puzzles and simplified variants are interleaved at a 1:1 ratio, regularizing the latent vector field to enforce zero updates on verified solutions.

## Key Experimental Results

### Main Results
On the primary Sudoku-Extreme and Maze-Hard benchmarks, Augmented HRM achieves decisive improvements over vanilla HRM and frontier LLM reasoners.

| Dataset | Metric | Ours (Augmented HRM) | Prev. SOTA (Vanilla HRM) | Gain |
|---|---|---|---|---|
| Sudoku-Extreme | Exact Accuracy | **96.9%** | 55.0% | +41.9% (vs 0.0% for o3-mini-high / R1) |
| Maze-Hard (30×30) | Exact Accuracy | **93.3%** | 74.5% | +18.8% |

### Ablation Study
Component-wise ablation on Sudoku-Extreme highlights how data mixing, input permutations, and parameter diversity resolve latent traps:

| Config | Metric (Exact Accuracy %) | Note |
|---|---|---|
| Baseline (Vanilla HRM) | 55.0% | single forward pass baseline |
| + Bootstrap | 64.2% | parameter-space ensemble of 10 checkpoints (+9.2%) |
| + Relabel | 73.2% | 9 input-permuted passes with majority voting (+18.2%) |
| + Bootstrap + Relabel | 85.4% | combining input and parameter perturbations (+30.4%) |
| + Data Mixing | 59.9% | restores fixed point stability on simple puzzles (+4.9%) |
| + Data Mixing + Bootstrap | 79.3% | data mixing combined with checkpoint bootstrapping |
| + Data Mixing + Relabel | 78.4% | data mixing combined with input permutations |
| **+ All (Augmented HRM)** | **96.9%** | full integration achieving state-of-the-art performance |

Ablation evaluation on the Maze-Hard dataset:

| Config | Metric (Exact Accuracy %) | Note |
|---|---|---|
| Baseline (Vanilla HRM) | 74.5% | default maze pathfinding accuracy |
| + Bootstrap | 92.1% | parameter diversity resolves terminal instability (+17.6%) |
| + Relabel (Invert Start/Goal) | 76.7% | bidirectional search variant (+2.2%) |
| **+ All (Augmented HRM)** | **93.3%** | cumulative gain of +18.8% |

### Key Findings
- Input relabeling provides the single largest individual performance leap (+18.2%), confirming that deterministic latent trajectories are highly sensitive to initial token encodings and benefit greatly from topological perspective shifts.
- Adjacent checkpoints from the same training trajectory exhibit high behavioral complementarity, disproving the assumption that the final checkpoint subsumes the problem-solving capacity of its predecessors.
- In Maze-Hard, solutions are almost always reached in the earliest segments, and failure is primarily caused by late-stage fixed-point drift; on Sudoku-Extreme, failure is dominated by entrapment in spurious attractors.

## Highlights & Insights
- **Empirical Refutation of Gradual Latent Reasoning**: Demonstrates that monotonic loss curves at the population level mask abrupt, step-wise "grokking" transitions occurring within individual inference samples.
- **"Guessing" as a Viable Scaling Dimension**: Establishes that scaling diverse "guess attempts" across input symmetries and checkpoint variations is an effective dimension for latent-space inference-time scaling.
- **Physical Landscape of Latent Entrapment**: Formalizes rule-violation energy barriers separating valid solutions from false fixed points, offering a geometric foundation for understanding recursive failure modes.

## Limitations & Future Work
- **Compute Overhead of Multiple Passes**: Multiple forward passes and voting schemes increase total inference FLOPs proportionately to the number of perturbed trajectories.
- **Heuristic Reliance on Domain Symmetries**: Token relabeling and maze inversion rely on explicit structural automorphisms, which may not translate directly to unconstrained natural language reasoning.
- **Absence of Autonomous Escape Dynamics**: The model currently relies on extrinsic perturbations rather than an intrinsic mechanism to detect when it has settled into a shallow local minimum.

## Related Work & Insights
- **vs Vanilla HRM (Wang et al., 2025a)**: Identifies previously unobserved fixed-point breakdowns on simple instances and develops non-destructive perturbations that boost performance without architectural modifications.
- **vs Tiny Recursive Model (Jolicoeur-Martineau, 2025)**: TRM achieves 87.4% on Sudoku-Extreme by altering recurrence depth, whereas Augmented HRM retains standard depth-scalable one-step gradients while reaching a higher accuracy of 96.9%.
- **vs LLM Sampling / Pass@k (Chen et al., 2021)**: LLM stochasticity arises from token-level softmax sampling, whereas Augmented HRM perturbs deterministic continuous trajectories across structured parameter and input transformations.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering mechanistic study linking dynamical systems theory and fixed-point breakdown to recursive latent reasoning models.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous trajectory visualizations, formal categorization of failure modes, and clear ablations across multiple benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally articulate narrative that systematically unpacks counterintuitive failures into actionable engineering solutions.
- Value: ⭐⭐⭐⭐⭐ Demystifies the nature of latent computation and establishes inference-time scaling principles for recursive architectures.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] A Mechanistic Analysis of Looped Reasoning Language Models](a_mechanistic_analysis_of_looped_reasoning_language_models.md)
- [\[NeurIPS 2026\] Do Latent-CoT Models Think Step-by-Step? A Mechanistic Study on Sequential Reasoning Tasks](do_latent_cot_models_think_step_by_step_a_mechanistic_study_on_sequential_reason.md)
- [\[ICML 2026\] Modeling Hierarchical Thinking in Large Reasoning Models](../../ICML2026/llm_reasoning/modeling_hierarchical_thinking_in_large_reasoning_models.md)
- [\[ICLR 2026\] Your Models Have Thought Enough: Training Large Reasoning Models to Stop Overthinking](../../ICLR2026/llm_reasoning/your_models_have_thought_enough_training_large_reasoning_models_to_stop_overthin.md)
- [\[NeurIPS 2026\] Convex Compositional Reasoning Models](https://en.papernotes.org/NeurIPS2026/llm_reasoning/convex_compositional_reasoning_models/)

</div>

<!-- RELATED:END -->

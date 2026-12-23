---
title: >-
  [Paper Note] TestBED: An Open-Source Toolkit for Bayesian Experimental Design
description: >-
  [ICLR 2027][Optimization & Theory][Bayesian Experimental Design] TestBED introduces a modular PyTorch toolkit for Bayesian experimental design and a large-scale controlled benchmark revealing how time embeddings, policy architectures, and estimator budgets shape performance.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Bayesian Experimental Design
  - Amortized Policy Learning
  - Expected Information Gain
  - Benchmarking
date: 2026-12-19
content_hash: 72cdc5316a563dd7
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/testbed_an_open-source_toolkit_for_bayesian_experimental_design/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/testbed_an_open-source_toolkit_for_bayesian_experimental_design/) for clean math rendering, diagrams, and cross-venue search.

# TestBED: An Open-Source Toolkit for Bayesian Experimental Design

**Conference**: ICLR 2027  
**arXiv**: [2611.06633](https://arxiv.org/abs/2611.06633)  
**Code**: [https://github.com/testbed-benchmark/testbed](https://github.com/testbed-benchmark/testbed)  
**Area**: Optimization & Theory  
**Keywords**: Bayesian Experimental Design, Open-Source Toolkit, Amortized Policy Learning, Expected Information Gain, Benchmarking  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/testbed_an_open-source_toolkit_for_bayesian_experimental_design/](https://en.papernotes.org/ICLR2027/optimization/testbed_an_open-source_toolkit_for_bayesian_experimental_design/)  

## TL;DR
TestBED is a modular, PyTorch-based open-source toolkit for Bayesian experimental design (BED) that decouples tasks, designers, objectives, and optimization algorithms to unify contemporary methods and enable a large-scale controlled benchmark across eight tasks, showing that implementation choices such as time embeddings and estimator accuracy often matter as much as the method itself.

## Background & Motivation
Bayesian experimental design (BED) offers a principled decision-theoretic framework for intelligent data acquisition across psychology, quantum physics, drug discovery, and beyond. Recent years have seen rapid methodological progress driven by amortized policy optimization (such as DAD), variational inference (JointVarPost), reinforcement learning (RL-BOED), and task-driven decision objectives (ActionBED). Despite these advances, real-world adoption lags far behind: practitioners must wade through fragmented research repositories or re-implement methods from scratch, with little guidance on which strategy fits their problem.

This bottleneck stems from the absence of standardized software infrastructure and controlled evaluation protocols. Existing software libraries—such as Pyro's `contrib.oed`, acebayes, or PyOED—are restricted to static designs, non-amortized updates, or linearized Gaussian approximations, leaving modern policy-based sequential BED unsupported. At the same time, research papers routinely rebuild training and simulation scaffolding for specialized settings like discrete responses, censored likelihoods, or stateful dynamical systems, while evaluating on different task subsets, horizons, neural architectures, and compute budgets. Consequently, it is often impossible to tell whether reported gains reflect genuine algorithmic progress or incidental engineering choices.

Building on PyTorch's automatic differentiation and bijective distribution transforms, it is now feasible to distill the BED lifecycle into orthogonal, composable software primitives. **Core idea: decompose Bayesian experimental design into four minimal abstract interfaces—Task, Designer, Objective, and Algorithm—augmented by rollout hooks and general-purpose REINFORCE gradient estimators, enabling reproducible controlled benchmarks and rapid exploration of new method combinations.**

## Method

### Overall Architecture
TestBED organizes the sequential experimental design pipeline around two principles: modularity and extensibility. A `Task` defines the underlying Bayesian model and admissible design space; a `Designer` interacts with the task over $T$ rounds to generate a `Rollout` containing the history of designs and observations; an `Objective` scores that rollout via expected utility or information-gain bounds; and an independent fitting `Algorithm` updates the designer's parameters. Lightweight hooks interleaved throughout the rollout loop allow methods to attach auxiliary computations—such as posterior approximations or downstream actions—without rewriting the core loop.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Abstraction & Design Priors<br/>Define p(θ), p(y|θ,x,h) & feasible space"] --> B["Designers, Rollouts & Hooks<br/>T-step interaction with auxiliary hooks"]
    B --> C["Unified Utility & REINFORCE<br/>sPCE / BA bounds or downstream loss"]
    C --> D["Decoupled Algorithms & Recipes<br/>Independent optimization & fair eval"]
    D -->|parameter updates| B
```

### Key Designs

**1. Task Abstraction & Design Priors: unifying heterogeneous probabilistic models and constrained design spaces**

BED problems span continuous and discrete outcomes, explicit and implicit likelihoods, and history-dependent dynamical systems, forcing prior codebases to duplicate broadcasting and constraint-handling boilerplate. TestBED encapsulates each problem in a base `Task` class where users declare event shapes for parameters, designs, and observations, supply a prior, and implement outcome sampling (plus log-probabilities for explicit models). Tensor broadcasting and runtime safety checks are handled automatically by the base class.

To handle constrained design spaces uniformly across methods, every `Task` also specifies a design prior $p(x)$ wrapping PyTorch distributions—including unconstrained Gaussians, bounded `Box` uniforms, and finite-pool `EmpiricalDistribution` objects. This prior simultaneously feeds random baselines and defines bijective transforms between unconstrained policy outputs and valid physical designs, preserving change-of-variables Jacobians while sparing neural policies from task-specific output scaling.

**2. Designers, Rollouts & Hooks: supporting diverse design paradigms through a single interaction loop**

Although BED strategies differ sharply in how designs are chosen, all sequential procedures share the same $T$-step loop of proposing a design, querying the task for an observation, and updating the history. TestBED implements this rollout engine once in the base `Designer` class, requiring concrete subclasses only to define `_step_design(state)`. Out of the box, this yields `RandomDesigner`, `StaticDesigner`, `SequentialDesigner`, and `PolicyDesigner`, paired with ready-to-use Attention (TNP-style) and DeepSets policy backbones.

For modern methods that compute extra quantities during or after data collection, TestBED exposes hooks at key stages of the rollout loop to read and augment `RolloutState`. ActionBED, for instance, attaches a terminal hook to emit a downstream parameter prediction, and JointVarPost similarly records variational posterior evaluations before returning a clean `Rollout` object. Only algorithms that fundamentally alter the interaction structure—such as ALINE's finite candidate-pool selection—require subclassing the designer loop.

**3. Unified Utility Objectives & Non-Reparameterizable REINFORCE: bridging discrete and censored likelihoods**

TestBED casts all BED training criteria as expected utilities over completed trajectories, $\mathcal{U}(\pi) = \mathbb{E}_{p(\theta, h_T \mid \pi)}[U(\theta, h_T)]$, treating expected information gain (EIG) as a special case. Objective modules consume `Rollout` objects to evaluate scalable sPCE lower bounds, sNMC upper bounds, Barber-Agakov variational bounds, or downstream losses, separating user-configurable rollout quantities from internal estimation mechanics like contrastive sampling.

When outcomes are discrete (as in Hyperbolic Temporal Discounting) or censored at boundary atoms (as in CES), pathwise gradients either do not exist or miss the derivative of the censoring probability with respect to the design. To close this gap, the authors derive new REINFORCE score-function gradient estimators (paired with leave-one-out baselines) for deterministic policies under both JointVarPost and ActionBED. For ActionBED with a deterministic design policy $\pi_{\mathcal{X}}^{\phi}$ and design-differentiable log-likelihood, the gradient of the downstream loss $\mathcal{L}(\phi)$ takes the form:

$$\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\phi} = \mathbb{E}_{p(\theta)p(h_T \mid \theta, \pi_{\mathcal{X}}^{\phi})}\!\left[\ell\big(\pi_{\mathcal{A}}^{\phi}(h_T), \theta\big)\frac{\mathrm{d}}{\mathrm{d}\phi}\log p(h_T \mid \theta, \pi_{\mathcal{X}}^{\phi}) + \frac{\mathrm{d}}{\mathrm{d}\phi}\ell\big(\pi_{\mathcal{A}}^{\phi}(h_T), \theta\big)\right]$$

Analogously, in JointVarPost the variational parameters $\psi$ are updated via standard pathwise amortized maximum likelihood, while the design policy parameters $\phi$ combine the score-function term with the total derivative of the learned reward through the designs. This enables both methods to run natively on discrete and censored tasks without relaxing the observation model.

**4. Decoupled Algorithms & Reproducible Recipes: isolating implementation factors for controlled benchmarking**

Optimization choices—such as initialization, learning-rate schedules, gradient clipping, and end-to-end SGD versus off-policy RL—can heavily alter performance even for an identical designer. TestBED separates fitting algorithms from designers, supplying shared checkpointing, logging, and hyperparameter-sweep utilities, and packages complete method specifications as reproducible recipes compatible with Hydra and Weights & Biases.

This separation lets researchers hold architecture, compute budget, and random seeds fixed while ablating a single design choice—such as adding time embeddings to DeepSets or comparing DAD and JointVarPost on the exact same Attention encoder—cleanly disentangling algorithmic merit from engineering details.

### Loss & Training
Across the benchmark, non-random methods span three objective families: (i) contrastive sPCE lower bounds used by DAD, Static design, and RL-BOED (where RL-BOED decomposes sPCE into telescoping per-step dense rewards with $L=10^5$ and optimizes via Soft Actor-Critic); (ii) the Barber-Agakov variational lower bound $\mathbb{E}[\log q_\psi(\theta \mid h_T) - \log p(\theta)]$ used by JointVarPost, trained from scratch with a 10-component (and ablated 1-component) conditional Gaussian mixture pushed through task-specific support bijections; and (iii) downstream decision losses used by ActionBED, including MSE and Combined MSE (CMSE), defined over coordinate errors $e_i$ as $\frac{1}{d_\Theta}\sum_i (e_i^2 + \log(e_i^2 + \epsilon))$ with $\epsilon = 10^{-6}$, targeting $\log\theta$ on Temporal Discounting and CES (MSE-L / CMSE-L).

For fair comparison, all policy-based methods share the same 3-layer, 4-head pre-norm Transformer design policy ($\sim 646\text{K}$–$663\text{K}$ parameters; ALINE uses its specialized TNP spine matched to $\sim 647\text{K}$ policy parameters) and train for a fixed 12-hour wall-clock budget on an NVIDIA GH200 Superchip across five seeds. Final EIG evaluation uses an unusually large budget of $L=10^9$ contrastive samples and $N=2{,}048$ outer rollouts to compute both sPCE lower bounds and sNMC upper bounds, yielding gaps smaller than seed-to-seed standard errors on most tasks. Downstream MSE is evaluated by refitting a 3-layer GELU MLP from scratch on top of each frozen designer over $8{,}192$ rollouts.

## Key Experimental Results

### Main Results
TestBED evaluates seven method families across eight tasks covering continuous/discrete responses, censored likelihoods, and stateful dynamical systems. The table below summarizes EIG upper bounds (sNMC, $L=10^9, N=2{,}048$, mean $\pm$ standard error over 5 seeds; sPCE lower bounds are tightly matched):

| Task (Horizon $T$) | Random | Static | DAD | JointVarPost ($m=10$) | ALINE | RL-BOED | ActionBED (MSE / CMSE*) |
|---|---|---|---|---|---|---|---|
| Location Finding ($30$) | $8.300 \pm 0.019$ | $8.867 \pm 0.013$ | $14.359 \pm 0.228$ | $18.775 \pm 0.298$ | $14.723 \pm 0.034$ | $12.190 \pm 0.022$ | $12.000$ / **$20.034 \pm 0.114$** |
| CES ($10$) | $9.786 \pm 0.101$ | $11.350 \pm 0.148$ | $12.705 \pm 0.853$ | $14.380 \pm 0.295$ | $14.754 \pm 0.042$ | $15.193 \pm 0.183$ | **$16.239 \pm 0.317$** / $13.677$ |
| Temporal Disc. ($20$) | $2.061 \pm 0.018$ | $2.572 \pm 0.011$ | **$4.811 \pm 0.031$** | $4.612 \pm 0.045$ | $4.499 \pm 0.057$ | $4.233 \pm 0.022$ | $3.371$ / $4.712 \pm 0.044$ |
| Pharmacokinetic ($10$) | $3.370 \pm 0.018$ | $4.053 \pm 0.018$ | **$4.079 \pm 0.008$** | $4.041 \pm 0.014$ | $3.808 \pm 0.005$ | $4.005 \pm 0.025$ | $2.754$ / $3.710 \pm 0.058$ |
| Michaelis-Menten ($20$) | $4.975 \pm 0.010$ | $5.978 \pm 0.015$ | **$6.010 \pm 0.009$** | $5.914 \pm 0.073$ | $5.984 \pm 0.017$ | $5.946 \pm 0.007$ | $5.627$ / $5.492 \pm 0.137$ |
| Stoch. Pendulum ($50$) | $2.340 \pm 0.016$ | **$3.982 \pm 0.018$** | $3.952 \pm 0.027$ | $3.890 \pm 0.036$ | $2.633 \pm 0.023$ | $3.891 \pm 0.015$ | $3.939$ / $3.957 \pm 0.015$ |
| Cart Pole ($50$) | $4.728 \pm 0.020$ | $7.148 \pm 0.018$ | **$7.186 \pm 0.017$** | $7.047 \pm 0.021$ | $4.736 \pm 0.043$ | $6.885 \pm 0.092$ | $6.721$ / $6.725 \pm 0.031$ |
| Double Pendulum ($50$) | $8.471 \pm 0.021$ | **$12.317 \pm 0.041$** | $12.050 \pm 0.169$ | $11.572 \pm 0.056$ | $8.070 \pm 0.106$ | $11.594 \pm 0.022$ | $11.332$ / $11.256 \pm 0.071$ |

*Note: On CES and Temporal Discounting, ActionBED entries correspond to log-scale targets MSE-L / CMSE-L. Single-component JointVarPost ($m=1$) slightly edges out $m=10$ on Location Finding ($18.879$) and CES ($15.276$).*

Rankings diverge noticeably when evaluated on downstream parameter-estimation MSE (refitted MLP on frozen designers, lower is better). Four representative tasks are shown below:

| Task | Static | DAD | JointVarPost ($m=10$ / $m=1$) | ALINE | ActionBED (MSE*) | ActionBED (CMSE*) |
|---|---|---|---|---|---|---|
| Location Finding | $0.090 \pm 0.001$ | $0.068 \pm 0.015$ | $0.030$ / $0.021 \pm 0.003$ | $0.0512 \pm 0.0005$ | **$0.009 \pm 0.0004$** | $0.019 \pm 0.001$ |
| Pharmacokinetic | $0.624 \pm 0.021$ | $0.734 \pm 0.046$ | $0.523$ / **$0.375 \pm 0.006$** | $0.477 \pm 0.007$ | $0.490 \pm 0.054$ | $0.390 \pm 0.013$ |
| CES ($\log\theta$) | $0.532 \pm 0.032$ | $0.311 \pm 0.035$ | $0.266$ / $0.141 \pm 0.012$ | $0.860 \pm 0.010$ | **$0.053 \pm 0.004$** | $0.178 \pm 0.027$ |
| Double Pendulum | $0.000201$ | $0.000200$ | $0.000218$ / $0.000180$ | $0.0027$ | $0.000146$ | **$0.000128 \pm 0.000005$** |

### Ablation Study
Controlled architecture and time-embedding ablation on Location Finding under the same 12-hour compute budget (reporting sPCE lower / sNMC upper bounds):

| Method | Attention ($+$ time) | Attention ($-$ time) | DeepSets ($+$ time) | DeepSets ($-$ time) |
|---|---|---|---|---|
| DAD | $14.334$ / $14.359$ | $5.654$ / $5.654$ | **$15.423$ / $15.587$** | $12.051$ / $12.052$ |
| RL-BOED | $12.188$ / $12.190$ | $12.121$ / $12.122$ | $12.017$ / $12.018$ | $12.058$ / $12.059$ |
| ActionBED (CMSE) | **$18.563$ / $20.034$** | $9.418$ / $9.418$ | $15.818$ / $16.144$ | $9.579$ / $9.579$ |

Trade-off between contrastive sample count $L$ and optimization throughput for DAD trained on Location Finding under a fixed 3-hour budget:

| Contrastive Samples $L$ | EIG Lower (sPCE) | EIG Upper (sNMC) | Avg. Gradient Steps | Note |
|---|---|---|---|---|
| $256$ | $12.568 \pm 0.084$ | $12.571 \pm 0.085$ | $28{,}355.8$ | Severe saturation, $\sim 2$ nats below plateau |
| $1{,}024$ | $13.683 \pm 0.184$ | $13.691 \pm 0.186$ | $27{,}448.0$ | Clear improvement in gradient signal |
| $2{,}048$ | $13.982 \pm 0.125$ | $13.992 \pm 0.127$ | $24{,}954.6$ | Still below saturation plateau |
| $4{,}096$ | **$14.615 \pm 0.175$** | **$14.637 \pm 0.179$** | $20{,}571.2$ | Reaches performance plateau |
| $16{,}384$ | $14.600 \pm 0.059$ | $14.623 \pm 0.060$ | $10{,}216.6$ | Half as many steps, same EIG with lower variance |

In addition, an ablation on Temporal Discounting (Table 15) shows that placing JointVarPost's variational Gaussian mixture on unconstrained coordinates $(\log k, \alpha)$ and pushing forward via an exponential transform on $k$ raises trained policy EIG from $4.327 \pm 0.081$ to $4.561 \pm 0.057$ nats.

### Key Findings
- **Time embeddings are critical even on exchangeable tasks**: Removing time embeddings drops Attention-based ActionBED from $20.034$ to $9.418$ nats and DAD from $14.359$ to $5.654$ nats on Location Finding, while adding time embeddings to DeepSets boosts DAD by more than $3.5$ nats. Because finite-horizon sequential BED is a finite-horizon MDP, the optimal policy depends on remaining steps, which pooling and layer normalization make difficult to infer implicitly. RL-BOED is insensitive because dense per-step rewards and separate critics handle temporal credit assignment.
- **No single method dominates, and static baselines are unexpectedly strong**: A well-tuned static design achieves the highest EIG on Stochastic Pendulum ($3.982$) and Double Pendulum ($12.317$) and closely rivals adaptive policies on Pharmacokinetic, Michaelis-Menten, and Cart Pole, indicating that several popular benchmarks have limited power to separate adaptive from non-adaptive strategies.
- **EIG and downstream utility frequently disagree**: On Pharmacokinetic, ActionBED trained directly on MSE reaches $0.490$ downstream MSE, underperforming both ActionBED trained on CMSE ($0.390$) and EIG-targeted single-component JointVarPost ($0.375$). Conversely, on Location Finding, ActionBED (CMSE) leads in EIG ($20.034$ nats) while ActionBED (MSE) achieves the lowest downstream MSE ($0.009$).
- **Asymmetric sensitivity to contrastive sample budget $L$**: Under a fixed compute budget, choosing $L$ too small causes severe sPCE ceiling saturation ($\log(L+1)$), costing $\sim 2$ nats at $L=256$, whereas increasing $L$ to $16{,}384$ incurs no measurable penalty despite halving the number of gradient steps. Practitioners should prioritize estimator accuracy over raw update throughput.
- **ALINE struggles on continuous dynamical systems**: Although the reimplementation closely reproduces published scores (Table 11), ALINE's reliance on a finite uniform candidate pool and myopic one-step policy-gradient weighting causes it to lag on continuous dynamical tasks, falling below random on Double Pendulum.

## Highlights & Insights
- **Implementation choices as first-class method specifications**: By isolating architecture, time embeddings, and compute budgets inside one toolkit, the paper proves that seemingly minor engineering choices often outweigh differences between algorithms. Future BED comparisons should specify policy architecture, estimator accuracy, and compute allocation as part of the method itself.
- **Exact REINFORCE estimators for non-reparameterizable likelihoods**: Deriving score-function gradients for deterministic policies in ActionBED and JointVarPost fills a concrete methodological gap, enabling both strong approaches to handle discrete and censored outcomes without altering the underlying statistical model.
- **Hook-based rollout extensibility**: Exposing lifecycle hooks around a single standardized rollout loop resolves the tension between uniform benchmarking and method-specific auxiliary heads (actions, variational posteriors, intermediate rewards), a clean software pattern transferable to active learning and RL benchmark suites.
- **Re-emergence of JointVarPost**: Rarely included as a baseline in recent BED literature, JointVarPost proves highly competitive once paired with an Attention encoder, support-respecting bijections, and equal compute—without incurring the memory overhead of sPCE's contrastive sample axis, and with a single Gaussian ($m=1$) often outperforming a 10-component mixture on downstream MSE.

## Limitations & Future Work
- **Task-bound modifications and asymmetric auxiliary capacity**: RL-BOED requires bounded design boxes for training stability and ALINE requires finite candidate pools, forcing task-space adjustments on unbounded problems. Moreover, because JointVarPost, RL-BOED, and ActionBED train auxiliary networks (posterior, critic, or action heads), only design-policy capacity—not total parameter count—is strictly matched.
- **Absence of implicit likelihood-free and high-dimensional tasks**: While the `Task` interface supports implicit models, all eight benchmark tasks feature explicit, differentiable log-likelihoods with low parameter dimension ($\le 4$), leaving likelihood-free methods (e.g., iDAD) and high-dimensional or LLM-based BED tasks for future expansion.
- **Limited discriminative power of existing dynamical benchmarks**: The strong showing of static designs on pendulum and cart-pole tasks highlights the need for new benchmark problems where long-horizon closed-loop adaptation provides unmistakable gains over open-loop schedules.
- **Theoretical link between training objectives and downstream utility**: Explaining why surrogate objectives like CMSE or single-component variational bounds outperform direct MSE minimization on downstream MSE—and how variational family complexity shapes policy optimization—remains an open research direction.

## Related Work & Insights
- **vs Pyro (`pyro.contrib.oed`)**: Pyro is a general probabilistic programming language whose OED module only estimates EIG for fixed designs and has seen minimal updates since 2020; TestBED is purpose-built for modern amortized sequential BED with first-class abstractions for tasks, policies, rollouts, and controlled benchmarking.
- **vs PyOED / acebayes / Optbayesexpt**: Prior specialized libraries target linearized/Gaussian inverse problems, coordinate-exchange static designs, or classical non-amortized sequential updates, whereas TestBED natively supports deep amortized policies alongside static and sequential baselines.
- **vs standalone research codebases (DAD, RL-BOED, ALINE, ActionBED)**: Individual paper repositories entangle algorithmic ideas with bespoke architectures and task variants; TestBED reproduces these baselines faithfully under one roof while introducing new REINFORCE estimators to cover previously unevaluated method–task pairs.

## Rating
- Novelty: ⭐⭐⭐⭐ [Sharp modular abstractions, controlled ablations, and new REINFORCE estimators for JointVarPost and ActionBED deliver high methodological clarity even without proposing a new algorithmic paradigm]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Spans eight heterogeneous tasks, seven method families, 12-hour GH200 compute-matched runs, and $L=10^9$ EIG bounds alongside crisp architecture, time-embedding, and contrastive-budget ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear, disciplined exposition with transparent reporting of hyperparameters, mathematical derivations, and negative findings across both main text and appendices]
- Value: ⭐⭐⭐⭐⭐ [Establishes a much-needed open-source foundation for modern amortized BED and provides immediately actionable empirical lessons on time embeddings, static baselines, and objective alignment]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] DiffBED: Scaling Bayesian Experimental Design to High-Dimensions](../../ICLR2026/optimization/diffbed_scaling_bayesian_experimental_design_to_high-dimensions.md)
- [\[ICLR 2027\] Online Automated Algorithm Design with Large Language Models](online_automated_algorithm_design_with_large_language_models.md)
- [\[ICLR 2027\] Search Hardness-Aware LLM-Based Problem Formulation for Expensive Simulation-Driven Design](search_hardness-aware_llm-based_problem_formulation_for_expensive_simulation-dri.md)
- [\[ICLR 2027\] Agentic Bayesian Optimization through Surrogate-Augmented Autoresearch](agentic_bayesian_optimization_through_surrogate-augmented_autoresearch.md)
- [\[ICLR 2027\] Prior-Amortized In-Context Bayesian Inference for Generalized Linear Mixed-Effects Models](prior-amortized_in-context_bayesian_inference_for_generalized_linear_mixed-effec.md)

</div>

<!-- RELATED:END -->

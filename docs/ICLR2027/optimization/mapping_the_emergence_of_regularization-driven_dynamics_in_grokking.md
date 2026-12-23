---
title: >-
  [Paper Note] Mapping the Emergence of Regularization-Driven Dynamics in Grokking
description: >-
  [ICLR 2027][Optimization & Theory][Grokking] Sliding short weight-decay pulses across the pre-generalization plateau reveals pre-generalization canalization where dose-ordered timing shifts persist while test-loss barriers collapse toward zero.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Grokking
  - Weight Decay
  - Training Dynamics
date: 2026-12-19
content_hash: 3e310017db748510
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/mapping_the_emergence_of_regularization-driven_dynamics_in_grokking/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/mapping_the_emergence_of_regularization-driven_dynamics_in_grokking/) for clean math rendering, diagrams, and cross-venue search.

# Mapping the Emergence of Regularization-Driven Dynamics in Grokking

**Conference**: ICLR 2027  
**arXiv**: [2608.25813](https://arxiv.org/abs/2608.25813)  
**OpenReview**: [https://openreview.net/forum?id=1nK74FrfKK](https://openreview.net/forum?id=1nK74FrfKK)  
**Area**: Optimization  
**Keywords**: Grokking, Weight Decay, Implicit Bias, Linear Mode Connectivity, Training Dynamics  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/mapping_the_emergence_of_regularization-driven_dynamics_in_grokking/](https://en.papernotes.org/ICLR2027/optimization/mapping_the_emergence_of_regularization-driven_dynamics_in_grokking/)  

## TL;DR
By sweeping short, fixed-duration weight-decay pulses across the pre-generalization plateau in grokking, this paper shows that models enter a regularization-driven regime well before visible generalization: timing shifts reorganize from unordered early responses into a stable, dose-ordered linear structure while test-loss barriers between perturbed and baseline generalization checkpoints collapse toward zero.

## Background & Motivation
In overparameterized neural networks, many parameter configurations achieve near-zero training loss yet behave very differently on unseen test data, leaving the final solution to the implicit bias of optimization. In standard supervised learning, training fit and test generalization unfold almost simultaneously, making it difficult to isolate the dynamics of solution selection. Grokking separates these two events in time: a model rapidly memorizes the training set, lingers on a long plateau of chance-level test accuracy, and only later generalizes abruptly. Prior studies of loss-landscape geometry, neural tangent kernel (NTK) evolution, and parameter perturbations show that training moves from an early, highly sensitive phase into a more stable and constrained regime, while recent theory (e.g., Boursier et al., Xu et al., Junior et al.) attributes delayed generalization to slow, regularization-driven motion along a manifold of training-loss critical points.

Yet it remains unclear when and how training actually enters this stable regularization-driven regime. Earlier intervention studies on grokking typically modify hyperparameters persistently across training, conflating early sensitivity with late-stage dynamics. Meanwhile, static checkpoint progress measures—such as Nanda et al.'s restricted-loss decomposition and Barak et al.'s feature amplification—offer almost no advance signal on certain grokking tasks (including the parity-matching task studied here), changing only about 50 epochs before test loss drops. Directly probing how the training state locally responds to regularization pressure during the chance-level plateau, and distinguishing whether perturbations redirect the model to a different solution or merely accelerate motion toward the same one, is therefore a key missing piece.

Drawing on Conrad Waddington's developmental biology concept of canalization, this paper treats the timing of generalization itself as a dynamical probe, applying temporary, reversible weight-decay pulses across the entire pre-generalization plateau and pairing the resulting timing shifts with linear mode connectivity and update-direction analyses. **Core idea: sweep the start time and magnitude of short weight-decay pulses across the pre-generalization plateau to construct a WD-response map alongside matched-checkpoint test-loss barriers, thereby mapping when solution selection becomes canalized under regularization-driven dynamics.**

## Method

### Overall Architecture
The proposed framework probes pre-generalization training dynamics through transient regularization interventions. Starting from a canonical grokking baseline trajectory (100% training fit, a long chance-level plateau, and a sharp rise in test accuracy), the method saves complete training states at regular intervals across the plateau. From each start checkpoint, it branches into ten temporary weight-decay perturbations of fixed duration before restoring the baseline coefficient and continuing training to generalization. The framework then aggregates generalization-time shifts into a two-dimensional WD-response map with chance-corrected dose-response linearity, and evaluates linear mode connectivity and joint-PCA update directions to test whether late pulses redirect trajectories to linearly separated basins or simply modulate speed along a shared manifold.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Canonical Grokking Baseline<br/>Save full plateau training states"] --> B["Sliding-Window WD Pulse Intervention<br/>Apply ±Δλ for τ epochs, then restore λ₀"]
    B --> C["Timing Response & Linearity Analysis<br/>Measure ΔT_α map and compute R²_corr"]
    C --> D["Mode Connectivity & Update-Direction Diagnostics<br/>Interpolate test-loss barrier + joint PCA"]
    D --> E["Identify Canalized Regime<br/>Collapsed barrier with ordered timing shifts"]
```

### Key Designs

**1. Sliding-Window WD Pulse Intervention: localizing regularization changes to probe instantaneous training dynamics**

Persistent hyperparameter edits alter the entire optimization trajectory and cannot isolate when local dynamics reorganize. The paper exploits AdamW's decoupled weight decay—which directly applies parameter shrinkage $-\eta\lambda\theta$ without modifying the loss function or gradient computation—to fork perturbed branches from an identical full training state $\mathcal{S}_{t_0}$ at each plateau start time $t_0$. Crucially, $\mathcal{S}_{t_0}$ preserves model parameters, AdamW first- and second-moment buffers, random-number-generator state, and data-sampling state, so branches at the same $t_0$ differ solely in their temporary weight-decay coefficient over a fixed window of length $\tau$:

$$\lambda(t)=\begin{cases}\lambda_{0}+\Delta\lambda,&t_{0}<t\leq t_{0}+\tau,\\ \lambda_{0},&t>t_{0}+\tau.\end{cases}$$

Positive pulses ($\Delta\lambda>0$) temporarily intensify shrinkage, whereas negative pulses ($\Delta\lambda<0$) temporarily relax it. Once the window ends, training resumes under identical baseline conditions, meaning any generalization difference observed thousands of epochs later reflects the dynamical memory of the training state at $t_0$. To verify that this reorganization is not specific to decoupled weight decay, the same transient pulse protocol is also applied to Junior et al.'s $\ell_1$-regularized grokking setup by scaling the $\ell_1$ penalty to $\lambda_0(1+r)$ for 500 updates before restoring $\lambda_0$.

**2. Timing Response & Linearity Analysis: quantifying when ordered regularization dynamics emerge on the plateau**

Visualizing individual runs does not establish when dose ordering emerges across random initializations with different grokking timescales. The paper tracks the first epoch $T_\alpha$ at which a model reaches a target test-accuracy threshold $\alpha$ (such as $0.75$, $0.90$, or $0.95$) and defines the generalization-time shift of a perturbed branch relative to the baseline as:

$$\Delta T_{\alpha}(t_{0},\Delta\lambda)=T_{\alpha}(t_{0},\Delta\lambda)-T_{\alpha}^{0}.$$

Negative values indicate earlier generalization and positive values indicate delayed generalization; evaluating $\Delta T_\alpha$ over the $(t_0,\Delta\lambda)$ grid produces the WD-response map. To align runs across seeds, each pulse start is mapped onto a normalized training-phase coordinate $\phi(t_0)=(t_0-t_{\mathrm{fit}})/(T_{0.60}^{0}-t_{\mathrm{fit}})\in[0,1]$ and binned at width $0.01$. For each pulse start, positive and negative doses (five magnitudes each) are separately fit linearly against $\Delta T_{0.90}$. Because five points yield an expected permutation correlation of $\overline{R^2}_{\mathrm{perm}}=1/4$ even under random ordering, the authors define a chance-corrected dose-response linearity metric:

$$R^{2}_{\mathrm{corr}}=\frac{R^{2}-1/4}{1-1/4}.$$

This scale equals $0$ under random response ordering and $1$ under exact linear dose-response, enabling cross-seed tracking of ordering onset and a Spearman synchrony test between consecutive phase-bin increments of $\bar{R}^2_{\mathrm{corr}}$ and log baseline relative weight norm $\ln r$.

**3. Mode Connectivity & Update-Direction Diagnostics: separating solution switching from speed modulation on a shared manifold**

Dose-ordered timing shifts alone could arise either because pulses push optimization into distinct, faster-generalizing basins or because pulses merely speed up or slow down traversal along the same connected slow manifold. To distinguish these possibilities, the paper extracts matched generalization checkpoints—endpoint $A$ where the baseline first reaches $95\%$ test accuracy and endpoint $B$ where the perturbed branch first reaches $95\%$—and evaluates test loss at 51 equally spaced points along the linear path $\theta(s)=(1-s)\theta_A+s\theta_B$. Following Entezari et al., the test-loss barrier is defined as:

$$B(A,B)=\max_{s\in\mathcal{G}}\Big[L_{\mathrm{path}}(s)-\big((1-s)L_{A}+sL_{B}\big)\Big].$$

Because both checkpoints share the same pre-pulse trajectory and the networks contain no BatchNorm layers, direct interpolation requires no permutation alignment. A barrier near zero indicates that both checkpoints lie in the same low-test-loss connected region. To rule out the confound that late pulses simply have fewer remaining epochs to diverge, the authors also compare early pulses against ordering-onset pulses separated by only 500 epochs, tracking centered-difference normalized update directions $u_t=(\theta_{t+25}-\theta_{t-25})/\|\theta_{t+25}-\theta_{t-25}\|_2$ every 50 epochs over several thousand post-pulse epochs within a shared per-run PCA basis.

### A Worked Example
Consider a representative Task 1 (parity matching) run: the baseline first reaches 100% training accuracy at epoch 375, remains near 50% chance-level test accuracy throughout a long plateau, and first crosses 95% test accuracy at epoch 8,625. Pulse starts are scanned every 25 epochs from epoch 375 up to $T_{0.95}^{0}-1000$ (epoch 7,625), yielding 331 start times and 3,310 perturbed branches for this single run. For early starts ($t_0\lesssim 5000$), response curves across magnitudes cross repeatedly with no stable ordering and produce substantial test-loss barriers at generalization. Around $t_0\approx 5000\text{--}5500$—roughly 4,000 epochs before the baseline reaches 90% test accuracy, while test performance is still at chance—the response map locks into a persistent monotonic dose ordering (stronger positive pulses accelerate generalization, stronger negative pulses delay it), and test-loss barriers rapidly collapse toward zero right around the onset of ordering.

### Loss & Training
All three main WD tasks use full-batch AdamW updates (one step per epoch, no learning-rate schedule) and share the exact same untuned pulse protocol ($\tau=500$ epochs, scan stride 25 epochs, $\Delta\lambda\in\{\pm 0.05,\pm 0.10,\pm 0.15,\pm 0.20,\pm 0.25\}$, continuation limit 40,000 epochs):
- **Task 1 (Parity Match)**: Concatenated 48-d one-hot encodings of two indices $(i,j)\in\{0,\dots,47\}^2$ (96-d input), binary same-parity label; 304 training entries sampled with replacement (267 distinct pairs) and 1,024 disjoint test pairs; 4-hidden-layer 128-unit $\tanh$ MLP with BCE-with-logits, LR $10^{-3}$, $\lambda_0=5.0$, 10,000 baseline epochs. Out of 1,000 seeds, 105 pass the plateau ($\ge 5000$), sharpness ($<1000$), and final accuracy ($\ge 0.95$) criteria; the first 30 are analyzed.
- **Task 2 (Sparse Parity)**: 50-d $\pm 1$ vectors whose binary label is the parity of bits $\{10,26,44\}$; 550 training and 1,000 test examples; same 4-layer MLP, LR $10^{-3}$, $\lambda_0=1.5$, 20,000 baseline epochs. Out of 508 seeds, 24 pass the criteria plus a monotonic-rise filter.
- **Task 3 (Factored Modular Addition)**: Unordered pairs $0\le x\le y\le 66$ predicting $(x+y)\bmod 67$; 570 training ($\approx 25\%$) and 1,708 test examples; shared embedding $E\in\mathbb{R}^{67\times 500}$, projections $P_{\mathrm{in}},P_{\mathrm{out}}$, ReLU hidden layer, and tied unembedding, cross-entropy scaled by $1/67$, LR $10^{-3}$, $\lambda_0=2.0$, $(\beta_1,\beta_2)=(0.9,0.98)$, 14,000 baseline epochs. Seeds 1–16 are used directly without screening.
- **$\ell_1$ Extension (Junior et al.)**: Modulo-97 addition with a matrix-product architecture (40% train split, minibatch size 2,048, Adam with LR $10^{-3}$ and no WD), cross-entropy plus $\ell_1$ weight penalty $\lambda_0=5\times 10^{-6}$, 500-update pulses every 50 updates with $r\in\{\pm 0.15,\pm 0.30,\pm 0.45,\pm 0.60,\pm 0.75\}$.

## Key Experimental Results

### Main Results
The table below summarizes the large-scale transient-intervention benchmark across all four grokking settings (70 baseline runs, 23,926 pulse starts, and 239,260 perturbed branches across the three main WD tasks):

| Task Setting | Baseline Runs | Pulse Starts | Avg. Starts / Run | Perturbed Branches | Baseline Regularization $\lambda_0$ | Core Dynamical Finding |
|---|---|---|---|---|---|---|
| Task 1 (Parity Match, 4-layer MLP) | 30 | 8,119 | 271 | 81,190 | 5.0 (AdamW) | Linear dose ordering ($R^2_{\mathrm{corr}}\to 1$) emerges ~4,000 epochs before generalization; test-loss barriers drop sharply toward 0 around ordering onset |
| Task 2 (Sparse Parity, 4-layer MLP) | 24 | 8,975 | 374 | 89,750 | 1.5 (AdamW) | Transitions from unordered plateau responses to stable dose ordering before generalization; late barriers collapse while ordered shifts persist |
| Task 3 (Factored Mod-67 Add., Shared Emb.) | 16 (unscreened) | 6,832 | 427 | 68,320 | 2.0 (AdamW) | Highly consistent across seeds 1–16; test-loss barriers are already low before dose ordering emerges, and ordered timing shifts persist |
| Main WD Tasks Total | 70 | 23,926 | — | 239,260 | 1.5–5.0 | Single untuned pulse protocol reproduces canalization across all three architectures and tasks |
| $\ell_1$ Mod-97 Addition (Junior et al.) | 3+ (representative) | Every 50 updates | — | — | $5\times 10^{-6}$ ($\ell_1$) | Directional response emerges before generalization, dose ordering appears closer to transition; training-loss barrier collapses late while test-loss barrier stays near zero |

### Ablation Study
Rather than modular component ablations, the paper conducts four targeted control and diagnostic analyses to rule out alternative explanations and benchmark against existing grokking progress measures:

| Control / Diagnostic Experiment | Metric & Setup | Result | Note |
|---|---|---|---|
| Linearity vs. Baseline Weight-Norm Synchrony (Task 1, 30 runs) | Relative weight-norm drift; Spearman correlation between consecutive phase-bin $\Delta\bar{R}^2_{\mathrm{corr}}$ and $\Delta\ln r$ | Weight norm stays within $\pm 4\%$ of training-fit value; median $\rho_\Delta=-0.03$ (95% CI $[-0.05, 0.01]$) | Rules out slow global weight-norm drift as the driver of response reorganization; ordering emerges while global norm is nearly constant |
| Early vs. Ordering-Onset Pulses (Task 1, seeds 2/4/9) | Pulse starts 500 epochs apart; joint-PCA trajectories of normalized update directions over thousands of post-pulse epochs | Early-pulse trajectories clearly deviate from baseline; ordering-onset trajectories largely overlap baseline | Rules out insufficient remaining training time as the primary cause of barrier collapse |
| Static Progress Measures vs. WD Probe (Task 1, seeds 2/4/9/21) | Nanda restricted test BCE; Barak parameter movement & 4th-layer $(24,24)$ joint-parity Fourier energy fraction | Restricted BCE drops only ~50 epochs before test BCE; parameter movement saturates early and Fourier energy stays near zero; WD ordering emerges ~4,000 epochs early | Demonstrates that transient perturbation probes detect dynamical reorganization thousands of epochs before static checkpoint metrics |
| Decoupled WD vs. $\ell_1$ Regularization | Identical transient-pulse protocol applied to AdamW vs. Adam + $\ell_1$ penalty | Both show pre-generalization directional/dose-ordered shifts and barrier collapse (in training-loss barrier for $\ell_1$) | Confirms that canalized regularization-driven dynamics extend beyond decoupled weight decay |

### Key Findings
- **Dose-ordered regularization dynamics emerge long before visible generalization and without global norm decline**: Across 30 Task 1 runs, chance-corrected linearity $R^2_{\mathrm{corr}}$ for both positive and negative pulses rises monotonically with training phase and approaches $1$ near the end of the plateau. Throughout this period, the baseline global weight norm stays within roughly $\pm 4\%$ of its value at training fit (median synchrony $\rho_\Delta=-0.03$), showing that regularization exerts an ordered timing effect well before sustained global norm contraction begins.
- **Barrier collapse alongside persistent dose-ordered timing shifts defines canalization**: As pulse starts move later into the plateau, test-loss barriers between perturbed and baseline 95%-accuracy checkpoints shrink toward zero, yet positive and negative pulses continue to advance or delay generalization in strict dose order. Late perturbations increasingly lose the ability to steer training into linearly separated generalization basins and instead act primarily as speed controls along a connected slow manifold.
- **Cross-task differences highlight how norm balance and connectivity interact**: In Task 1, loss-driven updates roughly offset AdamW shrinkage across most of the plateau until shrinkage eventually dominates right around generalization (explaining why long plateaus occur in only 105 of 1,000 seeds). By contrast, Tasks 2 and 3 display clearer late-stage global norm contraction, and Task 3 exhibits low test-loss barriers well before dose ordering emerges while reproducing consistently across all 16 unscreened seeds.

## Highlights & Insights
- **Turning generalization timing into a dynamical probe**: Instead of inspecting static weights or activations at isolated checkpoints, the authors fork identical full optimizer states with short reversible pulses and read out their long-horizon timing shifts. On Task 1—where both Nanda-style restricted loss and Barak-style Fourier energy remain flat until the very end—this probe reveals dynamical reorganization roughly 4,000 epochs in advance.
- **Operationalizing "canalization of solution selection"**: Using Waddington's epigenetic landscape as an organizing metaphor, the paper pairs two concrete observables—vanishing test-loss barriers (lateral confinement to a valley) and persistent linear dose-ordered timing shifts (adjustable longitudinal speed)—providing direct large-scale empirical support for theoretical models of slow-manifold regularization dynamics.
- **Rigorous state control and untuned cross-task generality**: Branching from full parameter, optimizer-moment, RNG, and data-sampling states eliminates implementation confounders, and a single fixed pulse configuration ($\tau=500$, 10 doses) works across three distinct tasks and $\lambda_0\in[1.5,5.0]$ totaling 239,260 branches. The same "transient hyperparameter pulse + downstream transition timing + mode connectivity" recipe could be adapted to probe phase transitions or implicit-bias shifts in broader optimization regimes.

## Limitations & Future Work
- **Dependence on small algorithmic tasks with clean plateaus (acknowledged by authors)**: All experiments are restricted to small full-batch algorithmic tasks (plus mod-97 addition) exhibiting a single sharp generalization jump after a long chance-level plateau. In larger, noisier deep learning tasks, test performance often improves in multiple stages or fluctuates, making a single generalization time $T_\alpha$ hard to define.
- **High computational cost and seed screening on two tasks**: Scanning hundreds of start times across ten doses and continuing each branch up to 40,000 epochs requires nearly 240,000 training runs, which is prohibitive at foundation-model scale. Moreover, Tasks 1 (105/1,000) and 2 (24/508) analyze screened canonical grokking seeds; although unscreened Task 3 seeds (1–16) confirm the phenomenon is not a screening artifact, behavior on non-canonical or multi-stage trajectories remains open.
- **Future directions**: Developing lightweight local surrogates—such as short-horizon gradient-regularization alignment or local curvature/manifold diagnostics that do not require full continuation to generalization—would enable extending canalization mapping to mini-batch SGD and large-scale pretraining dynamics.

## Related Work & Insights
- **vs Boursier et al. (2025) / Xu et al. (2026)**: Those theoretical works establish a two-timescale view of grokking in which rapid interpolation is followed by slow, regularization-driven norm minimization along a manifold of critical points. This paper provides the complementary empirical mapping tool, pinpointing when training actually enters that slow-manifold regime and showing it starts before global weight norm noticeably drops.
- **vs Nanda et al. (2023) / Barak et al. (2022)**: Prior progress measures rely on static checkpoint decompositions (Fourier-circuit restricted loss or feature amplification) to detect hidden progress. Here, static measures give almost no advance warning on Task 1 (~50 epochs), whereas transient WD pulses uncover the underlying dynamical reorganization ~4,000 epochs earlier.
- **vs Frankle et al. (2020) / Golatkar et al. (2019)**: Earlier linear mode connectivity and time-dependent regularization studies identified an early sensitive window followed by trajectory stabilization. By leveraging grokking's temporal separation between memorization and generalization, this paper shows that canalization from trajectory redirection to timing modulation completes while test accuracy is still at chance.
- **vs Junior et al. (2025)**: Junior et al. demonstrated that non-Euclidean regularizers such as $\ell_1$ or low-rank penalties can also induce grokking. Applying transient $\ell_1$ pulses to their mod-97 setup reproduces pre-generalization directional/dose-ordered responses and training-loss barrier collapse, generalizing the canalization picture beyond decoupled weight decay.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Using grokking's generalization timing as a dynamical probe for transient weight-decay pulses and pairing it with loss barriers to define canalization is an original and sharp methodology.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 70 baseline runs and 239,260 perturbed branches across three WD tasks plus an $\ell_1$ extension, backed by weight-norm synchrony, joint-PCA update directions, and Nanda/Barak progress-measure baselines.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative progression, an apt Waddington-landscape framing, and transparent reporting of screening rules, hyperparameters, and statistical definitions.
- Value: ⭐⭐⭐⭐☆ Offers a compelling empirical framework for studying implicit bias and regularization-driven slow manifolds, though currently confined to small-scale algorithmic settings.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Mapping the Solution-Set Structure of Grokking on Latin Squares](mapping_the_solution-set_structure_of_grokking_on_latin_squares.md)
- [\[ICLR 2027\] Weight Decay and Neuron Condensation: A Three-Stage Analysis of Two-Layer ReLU Networks](weight_decay_and_neuron_condensation_a_three-stage_analysis_of_two-layer_relu_ne.md)
- [\[ICLR 2027\] Search Hardness-Aware LLM-Based Problem Formulation for Expensive Simulation-Driven Design](search_hardness-aware_llm-based_problem_formulation_for_expensive_simulation-dri.md)
- [\[ICML 2025\] Emergence in Non-Neural Models: Grokking Modular Arithmetic via Average Gradient Outer Product](../../ICML2025/optimization/emergence_in_non-neural_models_grokking_modular_arithmetic_via_average_gradient_.md)
- [\[CVPR 2026\] Mapping Networks](../../CVPR2026/optimization/mapping_networks.md)

</div>

<!-- RELATED:END -->

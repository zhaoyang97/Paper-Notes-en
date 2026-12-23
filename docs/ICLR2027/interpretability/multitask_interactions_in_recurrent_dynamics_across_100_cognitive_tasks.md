---
title: >-
  [Paper Note] Multitask Interactions in Recurrent Dynamics across 100 Cognitive Tasks
description: >-
  [ICLR 2027][Interpretability][Recurrent Dynamics] Trains hierarchical Almost-Linear RNNs across 100 heterogeneous cognitive tasks to disentangle task separation, negative transfer, and forgetting-free adaptation.
tags:
  - ICLR 2027
  - Interpretability
  - Recurrent Dynamics
  - Multitask Learning
  - Almost-Linear RNN
date: 2026-12-19
content_hash: deeb066926fc2053
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/multitask_interactions_in_recurrent_dynamics_across_100_cognitive_tasks/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/multitask_interactions_in_recurrent_dynamics_across_100_cognitive_tasks/) for clean math rendering, diagrams, and cross-venue search.

# Multitask Interactions in Recurrent Dynamics across 100 Cognitive Tasks

**Conference**: ICLR 2027  
**arXiv**: [2610.33926](https://arxiv.org/abs/2610.33926)  
**OpenReview**: [https://openreview.net/forum?id=mHOeqQAdql](https://openreview.net/forum?id=mHOeqQAdql)  
**Code**: [https://github.com/psynamic-lab/multitask_interactions.git](https://github.com/psynamic-lab/multitask_interactions.git)  
**Area**: Interpretability  
**Keywords**: Recurrent Neural Networks, Multitask Interactions, Dynamical Mechanisms, Almost-Linear RNN, Task Similarity Spaces  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/multitask_interactions_in_recurrent_dynamics_across_100_cognitive_tasks/](https://en.papernotes.org/ICLR2027/interpretability/multitask_interactions_in_recurrent_dynamics_across_100_cognitive_tasks/)  

## TL;DR
This paper jointly trains hierarchical Almost-Linear RNNs (AL-RNNs) on a heterogeneous battery of 100 cognitive tasks, decoupling nonlinear capacity from low-dimensional task features to characterize task separation, motif reuse, negative transfer, and forgetting-free adaptation in shared recurrent dynamics.

## Background & Motivation
Task-trained recurrent neural networks (RNNs) serve as interpretable dynamical surrogates for studying how neural circuits implement cognitive computations via attractor dynamics. Historically, this paradigm focused on single tasks, and even recent multitask extensions (such as the 20-task suite of Yang et al., 2019, Driscoll et al., 2024, or benchmarks like NeuroGym and Mod-Cog) have remained relatively small and structurally homogeneous, with many tasks admitting sparse or even linear solutions. When multitask batteries scale up in size and heterogeneity—spanning disparate input structures, delay intervals, and computational demands—positive transfer can no longer be taken for granted, and it remains unclear when tasks reinforce or interfere with one another inside a shared dynamical system.

The core tension lies in balancing reuse against interference while preserving mechanistic interpretability. A shared recurrent backbone should compress and recycle common dynamical motifs across related computations, yet conflicting task rules (such as pro- versus anti-response variants) require active separation so that tasks do not overwrite one another. Flat unstructured joint RNNs force all tasks to compete for the same weights and suffer heavy interference, whereas independently trained per-task models sacrifice parameter sharing and transferability.

To systematically dissect multitask interactions under controllable complexity, **the core idea is to train a hierarchical Almost-Linear RNN (AL-RNN) across 100 cognitive tasks—independently varying piecewise-linear nonlinear capacity while modulating a shared recurrent backbone through low-dimensional task features via a linear hypernetwork—thereby exposing three complementary task-similarity spaces (task features, linear region usage, and state geometry) that explain task organization and predict pairwise transfer and leave-one-out adaptation.**

## Method

### Overall Architecture
The authors assemble a standardized battery of 100 supervised cognitive tasks (66 base paradigms plus 34 compositional variants) sharing a zero-padded input interface and a fixed five-channel masked readout. Each task is assigned a low-dimensional task feature vector mapped by a shared linear hypernetwork into task-specific AL-RNN parameters, where latent dimensionality and the number of ReLU units are decoupled. Once trained jointly, the model yields three complementary task-similarity spaces—feature cosine similarity, piecewise-linear region bitcode overlap, and activity principal-component overlap—which are analyzed to quantify task separation, pairwise transfer, and low-dimensional leave-one-out adaptation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["100 Heterogeneous Cognitive Tasks<br/>Zero-Padded Inputs + 5-Channel Masked Readout"] --> B["Hierarchical Multitask Hypernetwork<br/>Low-Dim Task Features → Shared Linear Map"]
    B --> C["Almost-Linear Recurrent Backbone (AL-RNN)<br/>M-Dim Latent State + Last P ReLU Units"]
    C --> D["Three Task-Similarity Spaces<br/>Task Features / Linear Region Bitcodes / State Geometry"]
    D --> E["Interaction & Transfer Analyses<br/>Joint Solvability + Pairwise Transfer + LOO Adaptation"]
```

### Key Designs

**1. Almost-Linear Recurrent Backbone (AL-RNN): decoupling latent dimensionality from nonlinear complexity**

To distinguish tasks that require rich state-space geometry despite being linearly solvable from those that genuinely demand nonlinear attractors, the model evolves an $M$-dimensional latent state whose recurrence applies ReLU nonlinearity $\phi(z)=\max(0,z)$ only to the final $P \le M$ units. Setting $P=0$ recovers a purely linear state-space model, whereas $P=M$ recovers a standard piecewise-linear RNN.

$$\bm{z}_t = \bm{A}\bm{z}_{t-1} + \bm{W}\,\Phi^*(\bm{z}_{t-1}) + \bm{C}\bm{s}_t + \bm{h}$$

Beyond acting as an exact capacity dial, this piecewise-linear structure makes nonlinear computation directly inspectable. At each timestep $t$, the binary activation pattern of the $P$ nonlinear units forms a bitcode $\bm{b}_t \in \{0,1\}^P$ indexing one of $2^P$ local linear regions, within which the network follows a linear state-space update. Measuring the mutual information $I(Q;R) = H(R) - H(R \mid Q)$ between task identity $Q$ and active region $R$ directly quantifies how strongly the network separates tasks by routing them into distinct nonlinear subregions.

**2. Hierarchical Multitask Hypernetwork: carving out a low-dimensional task-adaptation interface**

Training a single flat RNN on 100 heterogeneous tasks causes severe parameter competition, whereas training 100 isolated models eliminates cross-task sharing. The hierarchical formulation assigns each task $k$ a compact embedding $\bm{p}^{(k)} \in \mathbb{R}^{N_{\mathrm{feat}}}$ (only 16 dimensions in the main setting) and passes it through a shared linear hypernetwork $G_{\bm{\theta}_{\mathrm{group}}}$ to produce that task's full AL-RNN parameter set $\{\bm{A}^{(k)}, \bm{W}^{(k)}, \bm{C}^{(k)}, \bm{B}^{(k)}, \bm{h}^{(k)}\}$.

Because $G$ is linear, every task-specific dynamical system lies inside an $N_{\mathrm{feat}}$-dimensional linear subspace of parameter space. The shared group parameters receive gradients from all 100 tasks and preferentially encode reusable dynamical structure, while task-specific variation is localized entirely in the $N_{\mathrm{feat}}$ coordinates of $\bm{p}^{(k)}$. When adapting to a held-out task, freezing the shared backbone and optimizing only these 16 feature parameters prevents catastrophic forgetting by construction.

**3. Three Task-Similarity Spaces: characterizing task organization across features, regions, and geometry**

Verbal taxonomies from cognitive psychology often obscure whether two tasks rely on the same underlying dynamical computation. The trained hierarchical AL-RNN induces three reproducible pairwise similarity measures across the 100 tasks: cosine similarity of the hierarchical task features, overlap of visited piecewise-linear region (bitcode) distributions, and geometric overlap of the top five principal components (PCs) of task-specific recurrent activity.

From each similarity space, the authors define task isolation as a task's standardized mean distance to all other tasks. These three spaces uncover both shared dynamical motifs (such as distinct tasks reusing the same piecewise-linear ring attractor) and active rule separation (such as pro- and anti-variants occupying opposing linear subregions), while serving as quantitative predictors of transfer quality.

**4. 100-Task Heterogeneous Cognitive Battery and Unified Interface**

To test multitask scaling beyond small homogeneous suites, the authors compile 66 base cognitive paradigms spanning working memory, decision-making, perception, attention, timing, reasoning, and motor response, then apply four Mod-Cog-style modifiers (`+delay` inserting a retention gap, `+seq` adding angular drift during response, `+int` requiring angular-velocity integration across a variable delay, and `+int+seq` combining both) to create 34 compositional variants. All 100 tasks are zero-padded to a shared input dimension and evaluated through a unified five-channel readout (including a fixation channel) with task-specific timestep and channel masks.

### Loss & Training
Because tasks vary widely in trial duration, scored channels, and target scale, all models are jointly trained with a doubly normalized masked mean-squared-error objective. Each trial's error is averaged over its scored timesteps and channels and divided by that task's initial unweighted loss $L_{k(b)}^{(0)}$ (computed once before training and held fixed) so that every task contributes on a comparable gradient scale:

$$\mathcal{L} = \frac{1}{B}\sum_{b=1}^{B}\frac{1}{L_{k(b)}^{(0)}}\,\frac{1}{|M_b|\,|C_b|}\sum_{t\in M_b}\sum_{c\in C_b}\bigl(\hat{y}_{b,t,c}-y_{b,t,c}\bigr)^2$$

AL-RNN training additionally applies manifold attractor regularization (MAR, $\tau=0.01$) to the first half of recurrent units to encourage slow-timescale memory dynamics. Main experiments fix $M=64$ with 200 training trials and 256 test trials per task (batch size 64), trained with Adam (learning rate $5\times 10^{-4}$, weight decay $10^{-4}$, 100-epoch linear warmup followed by $0.999$ per-epoch exponential decay, global gradient norm clipping at 10) for up to 3,000 epochs with early stopping. Trial-level accuracy uses response-appropriate tolerances (e.g., angular error $<36^\circ$, scalar/vector error $<0.35\sigma$), and a task counts as solved if it exceeds 80% test accuracy in at least 3 of 5 random seeds.

## Key Experimental Results

### Main Results
Under matched parameter budgets (roughly 81K–87K parameters) and 200 training trials per task, hierarchical models consistently outperform both individually trained models and parameter-matched flat joint models across the 100-task battery:

| Model Configuration | Hidden Size $M$ | Nonlinear Units $P$ | Feature Dim $N_{\mathrm{feat}}$ | Test Accuracy (%) | Tasks Solved (/100) | Parameters |
|---------------------|-----------------|---------------------|---------------------------------|-------------------|---------------------|------------|
| Hierarchical AL-RNN (nonlinear) | 64 | 32 | 16 | **96.5 ± 0.3** | **94** | 82K |
| Hierarchical LSTM | 32 | – | 16 | 96.3 ± 0.1 | 94 | 87K |
| Hierarchical GRU | 32 | – | 16 | 95.6 ± 0.7 | 94 | 66K |
| Hierarchical Vanilla RNN | 64 | – | 16 | 93.8 ± 0.4 | 90 | 81K |
| Individual AL-RNN (per-task) | 23 | 16 | – | 91.3 ± 0.6 | 87 | 84K |
| Flat joint AL-RNN | 234 | 16 | – | 80.9 ± 4.3 | 65 | 81K |
| Hierarchical AL-RNN (linear) | 64 | 0 | 16 | 70.4 ± 0.3 | 45 | 81K |
| Individual AL-RNN (linear) | 23 | 0 | – | 64.1 ± 1.2 | 42 (52 in $\ge 1$ seed) | 83K |
| Flat joint AL-RNN (linear) | 234 | 0 | – | 51.1 ± 0.8 | 14 | 81K |

### Ablation Study
Varying the number of nonlinear units $P$ at fixed $N_{\mathrm{feat}}=16$ (Table 3) and comparing initialization strategies for leave-one-out adaptation (freezing a 99-task backbone and optimizing only the 16-dimensional task vector) highlight how sparse nonlinearity and initialization govern multitask capacity and reusability:

| Ablation Dimension / Config | Key Metric (Test Accuracy %) | Note |
|-----------------------------|------------------------------|------|
| Nonlinear capacity: $P=1$ ($36^\circ$ threshold) | 83.7 | A single ReLU unit already lifts accuracy well above linear (70.4%) |
| Nonlinear capacity: $P=2$ ($36^\circ$ threshold) | 89.2 | Adding just 2 nonlinear units yields nearly +19% gain |
| Nonlinear capacity: $P=8$ ($36^\circ$ threshold) | 94.4 | Sparse nonlinearity approaches the performance ceiling |
| Nonlinear capacity: $P=16$ ($36^\circ$ threshold) | 95.8 | Highest cross-space agreement between sharing and separation |
| Nonlinear capacity: $P=32$ ($36^\circ$ threshold) | **96.4** | Retains 90.2% even under a strict $15^\circ$ threshold ($P=1$ drops to 72.9%) |
| Nonlinear capacity: $P=64$ ($36^\circ$ threshold) | 95.9 | Full nonlinearity slightly dips, echoing sparse-nonlinearity benefits |
| Leave-one-out adaptation: mean-feature init | 84.5 ± 1.9 | Adapting 16 params with frozen backbone; limited by non-smooth loss landscape |
| Leave-one-out adaptation: best-source init (Oracle) | **92.1 ± 0.1** | Adapting only 16 params beats full individual models (91.3%, ~800 params/task) |

### Key Findings
- **Individual simplicity does not imply joint simplicity**: Although 52 tasks are individually solvable by linear models, a parameter-matched flat linear joint model solves only 14. As more individually linear tasks are combined, the required number of nonlinear units grows steadily and exceeds the idealized $\log_2 T$ lower bound, showing that separating concurrent computations itself demands nonlinearity.
- **Hierarchical conditioning enables compact sharing without over-fragmenting regions**: At $P=16$, mutual information between task identity and active linear regions reaches $\approx 5.0$ bits in the flat model (near the 100-task entropy ceiling of $\approx 6.64$ bits) versus only $1.6$ bits in the hierarchical model. Meanwhile, the hierarchical model exhibits higher cross-task overlap in top-5 activity PCs (0.26 vs. 0.14) and higher global variance explained by the top 5 PCs (0.43 vs. 0.32), demonstrating that low-dimensional task features relieve pressure on state geometry and linear regions.
- **Task-similarity spaces are reproducible and predict transfer and negative transfer**: For $N_{\mathrm{feat}}=16, P=16$, within-space seed reproducibility reaches $r \approx 0.76\text{--}0.78$, and feature similarity generalizes moderately across architectures (AL-RNN–LSTM $r=0.53$, AL-RNN–GRU $r=0.57$). Pairwise pretraining beats random initialization in ~70% of source-target pairs but causes negative transfer for certain tasks; task isolation negatively correlates strongly with leave-one-out source quality across all three spaces (features $\rho=-0.86$, geometry $\rho=-0.74$, linear regions $\rho=-0.53$; all $p<.001$) and modestly with individual-model pairwise transfer (geometry $\rho=-0.26$, linear regions $\rho=-0.23$).
- **Linear solvability predicts convergence speed**: In the $P=16$ joint model, individually linear tasks converge roughly 4–5 times faster than tasks requiring nonlinearity, and per-task convergence times align closely between individual and hierarchical models (Spearman $\rho \approx 0.86$).

## Highlights & Insights
- **A controllable dynamical microscope for large-scale multitask cognition**: Decoupling latent dimension $M$, nonlinear units $P$, and task-feature dimension $N_{\mathrm{feat}}$ makes it possible to separate intrinsic single-task complexity from interference-driven joint complexity across 100 heterogeneous tasks.
- **Representation-driven task spaces outperform verbal taxonomies**: Compositional variants of the same base family cluster tightly in feature space (mean cosine distance $0.21$ vs. $0.62$ across unrelated tasks), while differently named tasks such as `HeadDirection`, `NoiseCleaner+int`, and `PerceptualDM+int` sit close in geometry and region usage because they reuse the same piecewise-linear ring attractor (with heading decodable at $R^2=0.97$ from the bitcode alone).
- **Forgetting-free low-dimensional adaptation exposes a sharp landscape challenge**: Reaching 92.1% accuracy by tuning only 16 parameters on a frozen backbone proves that reusable dynamical motifs are already present, yet the drop to 84.5% from mean-feature initialization across all tested learning rates reveals a rugged loss landscape that motivates learned initialization priors.

## Limitations & Future Work
- **Dependence on task battery and recurrent architecture**: Findings are grounded in a 100-task supervised battery with low-dimensional abstract interfaces and RNN/AL-RNN architectures; because identical cognitive tasks can admit multiple dynamical solutions, generalization to reinforcement learning, spiking networks, or biological learning rules remains open.
- **Oracle gap in leave-one-out initialization**: The 92.1% leave-one-out result relies on an oracle selection of the best source task feature among the 99 pretrained tasks, whereas practical continual adaptation requires an auxiliary task encoder (e.g., Task2Vec-style priors) to predict good starting coordinates from limited trials.
- **No single global clustering partition**: Although local neighborhoods capture meaningful structure (base-variant families, shared ring attractors, pro-anti separation), clustering the three spaces independently yields low cross-space agreement (ARI $\approx 0.1\text{--}0.35$), indicating that cognitive task relationships form a continuous overlapping geometry rather than crisp disjoint clusters.

## Related Work & Insights
- **vs Yang et al. (2019) / Driscoll et al. (2024)**: Earlier multitask cognitive RNN studies demonstrated clustered units and reused dynamical motifs across ~20 structured tasks; this work scales to 100 heterogeneous tasks and systematically documents interference, rising joint nonlinear demand, and negative transfer.
- **vs Mod-Cog (Khona et al., 2023)**: Mod-Cog highlighted that many standard cognitive tasks admit simple or linear solutions and introduced compositional modifiers; this paper builds on those modifiers to assemble a 100-task benchmark while showing that individually linear tasks still demand nonlinearity when trained jointly.
- **vs Brenner et al. (2024, 2025)**: Prior work introduced AL-RNNs for interpretable dynamical systems reconstruction and hierarchical inference for time-series modeling; this paper unifies them for large-scale cognitive multitask learning and links the resulting similarity spaces quantitatively to pairwise transfer and leave-one-out adaptation.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Combining AL-RNNs with a hierarchical linear hypernetwork to dissect 100-task cognitive dynamics, separation mechanisms, and negative transfer offers a crisp, original analytical lens.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive validation across 100 tasks, matched-parameter multi-architecture baselines, tolerance sensitivity checks, 5-seed reproducibility, full pairwise transfer matrices, and 300 leave-one-out models.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured narrative progressing cleanly from individual complexity and separation mechanisms to task spaces and transfer prediction, with self-consistent figures and tables.
- Value: ⭐⭐⭐⭐☆ Provides a reproducible 100-task multitask dynamics benchmark and actionable insights for both computational neuroscience and forgetting-free continual adaptation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Causal and Interpretable Structures in LLM Compositional Tasks](causal_and_interpretable_structures_in_llm_compositional_tasks.md)
- [\[ICLR 2026\] Block Recurrent Dynamics in Vision Transformers](../../ICLR2026/interpretability/block_recurrent_dynamics_in_vision_transformers.md)
- [\[ICLR 2027\] Efficiency and robustness partition the solution space for memory in recurrent networks](efficiency_and_robustness_partition_the_solution_space_for_memory_in_recurrent_n.md)
- [\[ICLR 2027\] Understanding Mamba-3 through Oscillatory Dynamics](understanding_mamba-3_through_oscillatory_dynamics.md)
- [\[ICLR 2027\] Cognitive Expert Language Models Better Align with the Corresponding Brain Systems](cognitive_expert_language_models_better_align_with_the_corresponding_brain_syste.md)

</div>

<!-- RELATED:END -->

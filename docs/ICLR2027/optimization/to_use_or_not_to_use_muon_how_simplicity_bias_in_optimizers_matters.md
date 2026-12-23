---
title: >-
  [Paper Note] To Use or not to Use Muon: How Simplicity Bias in Optimizers Matters
description: >-
  [ICLR 2027][Optimization & Theory][Muon Optimizer] Analyzes how Muon's gradient orthogonalization trades away GD's dynamical simplicity bias for speed, causing simultaneous feature and head learning that can hurt shared representation and OOD generalization.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Muon Optimizer
  - Simplicity Bias
  - Spectral Gradient Descent
date: 2026-12-19
content_hash: e8461626900f6ba7
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/to_use_or_not_to_use_muon_how_simplicity_bias_in_optimizers_matters/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/to_use_or_not_to_use_muon_how_simplicity_bias_in_optimizers_matters/) for clean math rendering, diagrams, and cross-venue search.

# To Use or not to Use Muon: How Simplicity Bias in Optimizers Matters

**Conference**: ICLR 2027  
**arXiv**: [2603.00742](https://arxiv.org/abs/2603.00742)  
**OpenReview**: [https://openreview.net/forum?id=e0JZEibtrY](https://openreview.net/forum?id=e0JZEibtrY)  
**Area**: Optimization & Theory  
**Keywords**: Muon Optimizer, Simplicity Bias, Spectral Gradient Descent, Linear Attention Dynamics, Generalization  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/to_use_or_not_to_use_muon_how_simplicity_bias_in_optimizers_matters/](https://en.papernotes.org/ICLR2027/optimization/to_use_or_not_to_use_muon_how_simplicity_bias_in_optimizers_matters/)  

## TL;DR
This paper reveals the hidden inductive-bias cost behind Muon's fast convergence: orthogonalizing weight updates avoids gradient descent's saddle points, but eliminates sequential principal-component and head-by-head simplicity bias, making models more prone to fitting spurious cues and memorizing rather than uncovering generalizable shared structures.

## Background & Motivation
In deep learning practice, researchers invest heavily in architecture design and data engineering while treating the optimizer as a fixed default—historically Adam, and more recently Muon (MomentUm Orthogonalized by Newton-Schulz), whose wall-clock speed on the NanoGPT Speedrun led to rapid adoption in systems such as NanoChat and DeepSeek-V4. Existing studies of Muon overwhelmingly emphasize its convergence speed and its ability to learn imbalanced modalities or long-tail features uniformly. Yet different optimizers traverse distinct trajectories through the loss landscape, and those trajectories carry inductive biases that directly govern the functional properties and generalization behavior of the learned solution—an aspect of Muon that remains poorly understood.

Beneath this gap lies a fundamental trade-off. Gradient Descent (GD/SGD) from small initialization moves slowly because it follows saddle-to-saddle dynamics, learning principal components or attention heads sequentially in descending order of signal strength. Although slow, this staged trajectory acts as an implicit curriculum—known as dynamical simplicity bias—that guides the network toward low-rank, shared latent structures. Muon accelerates optimization by orthogonalizing its update matrices, equalizing all nonzero singular values to bypass saddles altogether. However, learning every direction simultaneously raises a critical question: when does abandoning this implicit curriculum degrade generalization or invite reliance on spurious correlations?

The authors approach this question by pairing solvable learning-dynamics theory with targeted diagnostic experiments. They abstract Muon into Spectral GD (exact SVD orthogonalization without momentum) to derive analytical trajectories for deep linear networks and multi-head linear attention, and then test those predictions with full Muon (and Adam) on nonlinear MNIST spurious-pixel classification, a multi-source linear routing task, and a two-layer causal softmax transformer on cyclic sequences. **Core idea: Muon's gradient orthogonalization buys speed by erasing dynamical simplicity bias—causing all features and attention heads to grow at the same rate—which hurts out-of-distribution generalization whenever discovering low-rank shared structure or prioritizing a stronger core feature over a spurious cue matters.**

## Method

### Overall Architecture
Rather than proposing a new optimizer, this paper establishes an analytical and empirical diagnostic framework that links Muon's update geometry to downstream generalization failure modes. On the theoretical side, the authors use Spectral GD as a tractable surrogate for Muon to contrast Gradient Flow (GF) and Spectral Gradient Flow (Spectral GF) across two canonical models: two-layer deep linear networks (feature/singular-value learning) and single-layer multi-head linear attention (head specialization). On the empirical side, these theoretical predictions are translated into three progressive diagnostic benchmarks—a nonlinear CNN with competing digit and spurious-pixel features, a multi-domain linear routing network testing shared representations, and a two-layer causal softmax transformer evaluated on unseen cyclic skips—creating a direct bridge from continuous-time spectral dynamics to practical architectures.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Muon Update Rule<br/>Newton-Schulz orthogonalization"] --> B["Spectral GD Surrogate<br/>Exact SVD without momentum"]
    B --> C["Deep Linear Network Dynamics<br/>Equal-rate quadratic mode growth"]
    B --> D["Multi-Head Linear Attention Dynamics<br/>Simultaneous head activation"]
    C --> E["Feature Competition & Shared-Rep Diagnostics<br/>MNIST spurious-pixel CNN & routing task"]
    D --> F["Transformer Cycle Extrapolation Diagnostic<br/>Two-layer causal softmax skip prediction"]
    E --> G["Inductive Bias Trade-off<br/>Speed gained by losing simplicity bias"]
    F --> G
```

### Key Designs

**1. Spectral GD Surrogate: Isolating Muon's Orthogonalization for Tractable Dynamics**

Muon operates on 2D weight matrices by applying Newton-Schulz iterations to approximately orthogonalize the momentum-accumulated gradient, aiming to set all nonzero singular values of the update to $1$. Because discrete momentum and approximate iterations complicate closed-form analysis, the authors study Spectral GD in theory: momentum is removed and the raw gradient $\nabla_{\boldsymbol{W}}\mathcal{L} = \boldsymbol{U}^{(t)}\boldsymbol{S}^{(t)}\boldsymbol{V}^{(t)\top}$ is orthogonalized via exact compact SVD, giving $\boldsymbol{W}^{(t+1)} = \boldsymbol{W}^{(t)} - \eta \boldsymbol{U}^{(t)}\boldsymbol{V}^{(t)\top}$. This simplification preserves Muon's defining spectral normalization so that Spectral GF can be directly compared against classical GF under identical initializations, while the empirical experiments (apart from the routing setup) switch back to full Muon to verify that the predicted effects persist in practice.

**2. Deep Linear Network Dynamics: From Saddle-to-Saddle Rank Growth to Simultaneous Saturation**

In a two-layer deep linear network ($\hat{y} = \boldsymbol{V}\boldsymbol{U}x$, MSE loss, infinitesimal initialization) with identity input covariance and joint diagonalizability between weights and the input-output correlation matrix $\Sigma_{yx}$ (singular values $s_1 \ge \dots \ge s_D$), standard GF learns principal components sequentially from largest to smallest along sigmoidal curves, escaping each saddle in time $\propto s_k^{-1}$. Under Spectral GF, orthogonalizing the gradient sets every active singular direction's growth rate to $1$, so all singular values of the product matrix $\boldsymbol{W} = \boldsymbol{V}\boldsymbol{U}$ follow identical quadratic trajectories:

$$\sigma_k(t) = \min\left(t^2, s_k\right)$$

Consequently, all principal components are learned simultaneously at the same speed, causing smaller singular values to saturate first in time $\propto \sqrt{s_k}$ without encountering saddle plateaus. While this eliminates GD's slow escape times, it removes the gradual rank-increasing simplicity bias. Moreover, in discrete-time Spectral GD (and even with momentum), once smaller modes nearly saturate, small residual noise along those directions is amplified to an $O(1)$ step by orthogonalization, inducing persistent oscillations at larger learning rates.

**3. Multi-Head Linear Attention Dynamics: Losing Head-by-Head Simplicity Bias**

To test whether this loss of simplicity bias carries over to transformer building blocks, the authors analyze a one-layer $H$-head linear self-attention model with rank-one key and query weights trained on in-context linear regression, assembling per-head value scalars and key/query vectors into $\boldsymbol{V}, \boldsymbol{K}, \boldsymbol{Q}$. Under small initialization and joint diagonalizability with the token covariance $\boldsymbol{\Lambda}$ (and $H=D$), GF exhibits staged saddle-to-saddle learning where head $j$ waits through a plateau of duration $T_j \approx 1/(\lambda_j^2 \epsilon_j)$ before activating. Under Spectral GF, orthogonalization drives all heads linearly at equal unit rate across $\boldsymbol{Q}, \boldsymbol{K}, \boldsymbol{V}$, yielding the effective weight trajectory:

$$\boldsymbol{Q}^\top \boldsymbol{V} \boldsymbol{K} = \sum_{j=1}^{D} \min\left[t^3, \frac{\lambda_j}{\hat{\lambda}_j}\right] \boldsymbol{g}_j \boldsymbol{g}_j^\top$$

where $\hat{\lambda}_j = \lambda_j^2\left(1 + \frac{1 + \mathrm{tr}(\boldsymbol{\Lambda})/\lambda_j}{N}\right)$, so in the $N \to \infty$ limit head $j$ converges in time $\propto \lambda_j^{-1/3}$ independently of initialization $\epsilon_j$. Crucially, simulations without joint diagonalizability, with excess heads ($H=20, D=2$), and on un-reparameterized full matrices $\boldsymbol{W}_K, \boldsymbol{W}_Q, \boldsymbol{W}_V$ confirm the same contrast: GD activates only as many heads as the task requires, whereas Spectral GD activates all heads simultaneously and loses silent alignment.

**4. Feature Competition & Shared-Rep Diagnostics: Connecting Equal-Rate Learning to Spurious Cues and Memorization**

To observe deep-linear predictions in richer settings, the authors construct two diagnostic tasks. First, in a 4-layer CNN trained on MNIST augmented with a label-predictive single-pixel spurious feature, they evaluate on Test (both aligned), Digit only, and two conflicting evaluators (`Misaligned; label=digit` and `Misaligned; label=pixel`). They bridge theory to accuracy curves via a competitive feature-presence mapping from hypothesized feature strength $s_i(t)$ to presence $p_i(t) = s_i(t)\min\left(\frac{1}{\max_t s_i(t)}, \frac{1}{s_1(t)+s_2(t)}\right)$, showing how SGD relies on the digit feature much longer while Muon absorbs the spurious pixel early—and sweeping pixel intensity demonstrates that the winning optimizer depends on the interplay between simplicity bias and feature strength.

Second, in a multi-source linear routing task ($M=7$ input/output domains sharing a $64 \times 64$ linear hidden layer, trained only on adjacent domain pairs $(j, j)$ and $(j, j+1)$), GD's "pathway counting" dynamics scale growth rates by the number of pathways $P$ passing through a shared unit, exponentially favoring a low-rank shared representation. Spectral GD's orthogonalization cancels this $P$-dependence, removing the incentive to share representations across unseen domain pairs.

**5. Transformer Cycle Extrapolation Diagnostic: Probing Multi-Head Generalization**

Mirroring the linear-attention theory, the authors evaluate a two-layer causal softmax transformer (2 heads per layer, RoPE, no MLPs, one-hot inputs) on a cyclic next-token prediction task modulo $N=8$. Models train on skip set $\{1, 2, 3, -1, -3\}$ and are tested on the held-out skip $-2$, where observing the forward-backward symmetries $(1,-1)$ and $(3,-3)$ alongside skip $2$ permits structural extrapolation. This cleanly separates low-rank, unified head representations from solutions that distribute individual skips across equally active heads.

### Loss & Training
All experiments are small-scale controlled runs executed on a single L40 GPU (under 8GB RAM, minutes per run). Deep linear networks and the routing task use MSE loss with small Gaussian initialization (e.g. variance $0.01$). The MNIST two-feature CNN (2 conv layers with 32/64 filters + 2 FC layers of 128/10, weights initialized from $\mathcal{N}(0, 0.01^2)$) is trained with cross-entropy loss, batch size 64, for 10 epochs (and 100 epochs for stability checks), using momentum $0.95$ for both SGD and `SingleDeviceMuonWithAuxAdam` (Muon LR $80\times$ base Adam LR, weight decay $0.1$). The two-layer attention-only transformer (head rank 12, sequence length 80) is trained for 40,000 steps with batch size 512 on MSE next-token loss (SGD LR $0.2$ on layer 2, $5\times$ on layer 1, momentum $0.9$; `SingleDeviceMuon` LR $0.0003$, momentum $0.95$, weight decay $0$).

## Key Experimental Results

### Main Results
Because the paper presents learning-dynamics curves, weight visualizations, and qualitative OOD comparisons rather than summary tables, the table below synthesizes the primary empirical findings across all five settings:

| Task & Model | Evaluation / OOD Setup | SGD / GD | Muon / Spectral GD | Adam / AdamW | Core Contrast |
|---|---|---|---|---|---|
| Deep linear network (2-layer, MSE) | Singular-value trajectory & convergence time | Sequential sigmoidal learning ($\propto s_k^{-1}$) with saddle plateaus | Simultaneous quadratic growth ($\propto \sqrt{s_k}$), no saddles, discrete oscillations | SignGD matches Spectral GD on diagonal linear nets, also bypassing saddles | Speedup comes directly from erasing rank-wise simplicity bias |
| MNIST + spurious pixel (4-layer CNN, CE) | Default pixel intensity $1$; Digit-only peak & `L=D` vs `L=P` dominance | Relies solely on digit longer; higher Digit-only peak; digit dominates final solution (`L=D` > `L=P`) | Separates Test/Digit curves early; pixel dominates final solution (`L=P` > `L=D`) | Also trails SGD at low intensity; surpasses SGD at high intensity | Spurious-feature winner depends on optimizer-data strength interaction |
| Multi-source routing ($M=7$, $64\times 64$ shared layer) | Unseen input-output domain pairs & hidden-layer rank | Generalizes to all unseen domain pairs; low-rank hidden layer ($\mathrm{rank}=4$) | Fits seen pairs only; fails on unseen pairs; heavy-tailed high effective rank | Not separately plotted in main routing figure | Both reach zero training loss, but Spectral GD memorizes pair-by-pair |
| Multi-head linear attention (in-context LR, $D=2, H=2/20$) | Head activation order & redundant head usage | Head-by-head activation ($\propto 1/(\lambda_j^2\epsilon_j)$); activates only needed heads when $H=20$ | All heads activate together ($\propto \lambda_j^{-1/3}$ as $N\to\infty$); activates all 20 heads | Not separately plotted in Section 5 | Spectral GD loses head-wise simplicity bias and silent alignment |
| Cyclic skip prediction (2-layer causal softmax transformer, $N=8$) | Train skips $\{1,2,3,-1,-3\}$; extrapolate to unseen skip $-2$ | Extrapolates to skip $-2$ nearly as well as skip $2$; low-rank, single-head-dominant weights | Fails to extrapolate to skip $-2$; uses both heads much more evenly | Adam and AdamW also fail to generalize to unseen skip $-2$ | Equal head usage prevents abstracting the shared cyclic structure |

### Ablation Study
Appendices D and E provide extensive ablations on spurious correlation strength, transformer architecture variants, regularization, and curricula:

| Experiment / Variant | Key Observation | Note |
|---|---|---|
| MNIST spurious-pixel intensity sweep (low $\to$ high) | SGD wins at low intensity; crossover occurs at higher intensity where Muon and Adam win | Simplicity bias helps when the true feature is stronger, but locks onto the spurious cue once pixel strength dominates |
| Partial spurious correlation ($\alpha=0.95, 0.90$), 100-epoch run & linear probe | Same intensity crossover holds; SGD remains digit-dominant at 100 epochs; final-layer linear probe gets perfect accuracy on both misaligned sets | Confirms `L=D` drop stems from growing pixel-feature competition rather than digit transience or metastability |
| Transformer held-out skip $-1$ and 3-head / 4-head variants | SGD consistently generalizes to the unseen skip; Muon fails in all configurations | Shows the extrapolation gap is not specific to skip $-2$ or 2 heads |
| Transformer Muon weight decay ($0.1, 0.2$) or single-head setup | Neither stronger weight decay nor reducing to 1 head enables Muon to generalize to skip $-2$ | Uniform weight decay constrains all heads equally and cannot restore sequential head ordering |
| Transformer with CE loss / LayerNorm / MLPs / smaller head rank ($R=8, 4$) | Under CE, fixed LayerNorm, MLPs, or rank $R \in \{8, 4\}$, SGD also loses extrapolation to skip $-2$ or becomes unstable | Highlights that SGD's clean extrapolation relies on relatively pure saddle dynamics that standard components perturb |
| Curricula on cycle task (4 data curricula vs dynamic weight-activation curriculum) | All 4 staged skip data curricula fail for Muon; dynamic "head-by-head, neuron-by-neuron" weight activation restores skip $-2$ generalization for AdamW (LR-sensitive) | Pinpoints simultaneous weight/head activation as the root cause; Muon's orthogonalization precludes direct masked weight curricula |

### Key Findings
- **Simplicity bias is not universally harmful under spurious features**: Contrary to prior narratives claiming SGD's simplicity bias always loses to Adam and Muon on spurious correlations, SGD outperforms both when the core signal is stronger than the spurious cue, and only loses once spurious intensity crosses a threshold.
- **Shared structure depends on pathway-counting and head-by-head separation**: In both the routing and cycle tasks, SGD and Muon/Spectral GD converge to near-zero training loss, yet SGD discovers low-rank shared solutions that generalize out of distribution while Muon spreads capacity across dimensions and heads to memorize seen combinations.
- **Data curricula cannot substitute for sequential weight activation**: Presenting cycle skips in stages still fails under Muon because orthogonalization activates all heads immediately; only explicitly staging which heads and rows are allowed to update (demonstrated on AdamW) recovers extrapolation.

## Highlights & Insights
- **Unifies optimization speed and inductive bias under one spectral lens**: Showing that bypassing saddle points and losing dynamical simplicity bias are two sides of the same orthogonalization coin challenges the field's default "faster loss reduction = better optimizer" assumption.
- **First analytical Spectral GF dynamics for multi-head linear attention**: Extending Zhang et al. (2025) from GF to Spectral GF distinguishes principal-component simplicity bias from head-wise simplicity bias, proving that gradient orthogonalization eliminates both.
- **Clean bridge from linear singular values to nonlinear CNN feature competition**: By pairing conflicting `Misaligned` evaluators with a simple normalized presence formula, the authors make abstract singular-value dynamics directly observable in a nonlinear cross-entropy CNN.
- **Actionable implications for large-scale optimizer design**: The analysis directly informs practical choices such as applying Muon per attention head rather than across concatenated heads (as explored in GLM-5) and suggests that tasks requiring reusable rule abstraction (e.g., mathematical reasoning) may benefit from controlled, non-uniform regularization or staged head activation.

## Limitations & Future Work
- **Small-scale controlled benchmarks only**: All experiments run on a single L40 GPU with tiny models (4-layer CNN, linear routing network, 2-layer attention-only transformer), leaving open how strongly these generalization trade-offs manifest in billion-parameter LLM pretraining and real-world reasoning benchmarks.
- **Fragility of the transformer extrapolation gap to standard components**: As candidly documented in Appendix E.2, adding cross-entropy loss, LayerNorm, MLPs, or reducing head rank causes SGD itself to lose generalization to skip $-2$, limiting how directly the toy cycle result transfers to full production transformers.
- **Theoretical assumptions and lack of tabular summary metrics**: The linear-attention theorem assumes joint diagonalizability and $H=D$, and Spectral GD is sensitive to reparameterization (though Appendix D.5 empirically validates relaxed setups); furthermore, the paper relies on visual plots rather than multi-seed quantitative tables.
- **Future directions**: Designing spectral optimizers that retain large-scale stability and fast saddle escape while reintroducing controllable simplicity bias—for instance via per-head weight decay schedules, per-head orthogonalization, or smooth progressive rank/head activation—remains an open and high-impact challenge.

## Related Work & Insights
- **vs Vasudeva et al. (ICLR 2026) & Wang et al. (ICLR 2026)**: Prior work highlights Muon's advantages on imbalanced classes, tail-end associative memory, and settings where a dominant spurious feature appears in 99% of samples. This paper builds on the same spectral framework but flips the lens, showing that uniformly "rich" isotropic representations can backfire when core features dominate or when low-rank shared abstraction is required.
- **vs Zhang et al. (ICML 2025 / ICLR 2026) & Saxe et al. (ICLR 2014 / ICML 2022)**: These foundational papers establish saddle-to-saddle dynamics, pathway-counting shared representations, and head-by-head linear-attention learning under GD. This work extends that theoretical lineage to Spectral GD/Muon, revealing how non-Euclidean orthogonalized updates reshape attention dynamics.
- **vs Liu et al. (2026) (concurrent work)**: Concurrent empirical evidence shows that Muon-pretrained and fine-tuned GPT-2 models memorize more than Adam and SGD counterparts; this paper supplies a concrete dynamical explanation rooted in the loss of simplicity bias and simultaneous head activation.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Timely, sharp critique of Muon's inductive-bias trade-off coupled with the first analytical Spectral GF dynamics for multi-head linear attention.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Cohesive theory-to-diagnostic progression with candid, thorough ablations in the appendix, though limited to small toy models and lacking quantitative summary tables.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative from intuition and theorems to diagnostic probes and Q&A ablations, making the central insight effortless to grasp.
- Value: ⭐⭐⭐⭐⭐ Establishes an important reminder that faster optimization is not a free lunch, laying conceptual groundwork for analyzing and improving the inductive biases of spectral optimizers.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Muon is Not That Special: Random or Inverted Spectra Work Just as Well](muon_is_not_that_special_random_or_inverted_spectra_work_just_as_well.md)
- [\[ICLR 2027\] The Road Taken: The Role of Optimizers at the Edge of Stability](the_road_taken_the_role_of_optimizers_at_the_edge_of_stability.md)
- [\[ICLR 2027\] Muon with Finite Newton–Schulz: The Smoothing Benefit in Nonsmooth Nonconvex Optimization](muon_with_finite_newtonschulz_the_smoothing_benefit_in_nonsmooth_nonconvex_optim.md)
- [\[NeurIPS 2026\] Muon Does Not Converge on Convex Lipschitz Functions](../../NeurIPS2026/optimization/muon_does_not_converge_on_convex_lipschitz_functions.md)
- [\[ICLR 2026\] Saddle-to-Saddle Dynamics Explains A Simplicity Bias Across Neural Network Architectures](../../ICLR2026/optimization/saddle-to-saddle_dynamics_explains_a_simplicity_bias_across_neural_network_archi.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] CRNDiff: Count-Native Diffusion Framework via Chemical Reaction Networks
description: >-
  [ICLR 2027][Computational Biology][Count-Native Diffusion] CRNDiff formulates count-space diffusion via stochastic chemical reaction networks with a closed-form birth-death kernel, spectral terminal-time calibration, and tilted Feynman-Kac steering for rare single-cell subpopulations.
tags:
  - ICLR 2027
  - Computational Biology
  - Count-Native Diffusion
  - Chemical Reaction Networks
  - Single-Cell RNA-seq
  - Feynman-Kac Steering
date: 2026-12-19
content_hash: 2cb5578fc5a4c061
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/computational_biology/crndiff_count-native_diffusion_framework_via_chemical_reaction_networks/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/computational_biology/crndiff_count-native_diffusion_framework_via_chemical_reaction_networks/) for clean math rendering, diagrams, and cross-venue search.

# CRNDiff: Count-Native Diffusion Framework via Chemical Reaction Networks

**Conference**: ICLR 2027  
**arXiv**: [2609.31149](https://arxiv.org/abs/2609.31149)  
**OpenReview**: [https://openreview.net/forum?id=MIu0NmpXXq](https://openreview.net/forum?id=MIu0NmpXXq)  
**Code**: [https://anonymous.4open.science/r/CRNDiff-EDCA/](https://anonymous.4open.science/r/CRNDiff-EDCA/)  
**Area**: Computational Biology  
**Keywords**: count-native diffusion, chemical reaction networks, single-cell RNA-seq, Feynman-Kac steering, rare subpopulation generation  
**Web**: [https://en.papernotes.org/ICLR2027/computational_biology/crndiff_count-native_diffusion_framework_via_chemical_reaction_networks/](https://en.papernotes.org/ICLR2027/computational_biology/crndiff_count-native_diffusion_framework_via_chemical_reaction_networks/)  

## TL;DR
CRNDiff formulates count-native diffusion through stochastic chemical reaction networks, using an independent birth-death instantiation to obtain closed-form transition kernels, data-driven spectral terminal-time selection, and two-stage tilted Feynman-Kac steering that achieves top conditional fidelity and improved genealogical diversity on rare human heart scRNA-seq cell types without retraining the generator.

## Background & Motivation
Scientific measurements such as single-cell RNA sequencing (scRNA-seq) naturally take the form of nonnegative integer counts, which exhibit both discrete ordering and no intrinsic upper bound. Continuous-state diffusion models approximate this integer lattice with continuous coordinates, distorting discrete count statistics, while finite-state discrete diffusion models (such as D3PM and MDLM) treat states as unordered finite tokens without native lattice structure. Although recent count-native generative models—including Blackout Diffusion and CountsDiff via pure-death or thinning dynamics, as well as Count Bridges and Count-FM via birth-death processes—operate directly on nonnegative integers, each is built around a specific transition mechanism rather than a general, compositional framework for specifying admissible state jumps and state-dependent rates.

A second core challenge in single-cell generation is conditional sampling of rare subpopulations under highly imbalanced cell-type distributions (for example, neuronal cells in an adult human heart atlas). Latent-variable single-cell generators such as scVI, scANVI, and CFGen often lose conditional purity or suffer distributional drift on rare populations. Conversely, applying standard sequential Monte Carlo (SMC) or Feynman-Kac (FK) inference-time steering to a frozen unconditional diffusion generator concentrates importance weights onto a tiny subset of trajectories whenever the target subpopulation has low prior mass, triggering severe genealogical degeneracy and degrading sample fidelity.

This paper approaches count-space diffusion through stochastic chemical reaction networks (CRNs), whose reaction channels and mass-action propensities naturally define compositional Markov jump processes on $\mathbb{Z}_{\geq 0}^S$ and admit probability-generating-function (PGF) representations with exact solutions for first-order systems. **Core idea: instantiate a count-native diffusion model with an independent birth-death CRN so that its closed-form transition kernels and factorial-cumulant decay jointly enable exact Markov-bridge reverse sampling, sweep-free spectral terminal-time calibration, and two-stage tilted Feynman-Kac inference-time steering for rare subpopulations.**

## Method

### Overall Architecture
CRNDiff separates unconditional count-space generator learning from inference-time conditional steering. During training, an independent birth-death CRN progressively noises input count vectors $\mathbf{n}_0 \in \mathbb{Z}_{\geq 0}^S$ toward a product-Poisson stationary distribution, a spectral excess-covariance criterion sets the terminal noising time $T_O$ directly from the data, and a gene-attention Transformer posterior network $Q_\theta(\mathbf{n}_0 \mid \mathbf{n}_t, t)$ is trained via cross-entropy. At inference time, the generator remains frozen: for any target cell type, marginal tilting first adapts the reverse proposal toward target one-dimensional marginals, and a residual discriminator constructs Feynman-Kac potentials that reweight and resample particles along the reverse chain to match the target joint distribution.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Count Data n_0<br/>N cells x S genes"] --> B["Independent Birth-Death CRN Noising<br/>Binomial survival + Poisson birth kernel"]
    B --> C["Spectral Terminal-Time Calibration<br/>Generalized eigenvalue decay to MP floor"]
    C --> D["Train Frozen Posterior Q_theta<br/>Per-gene categorical cross-entropy"]
    D --> E["Marginally Tilted Reverse Proposal<br/>Tempered 1D density-ratio reweighting"]
    E --> F["Residual Discriminator & FK Steering<br/>GBDT odds potentials + ESS resampling"]
    F --> G["Target Subpopulation Count Samples<br/>Terminal weighted systematic draw"]
```

### Key Designs

**1. Independent Birth-Death CRN Noising: closed-form count kernels and exact bridge sampling on the integer lattice**

To avoid continuous relaxations or finite-vocabulary truncations, CRNDiff casts forward noising as a continuous-time Markov jump process governed by a stochastic CRN. In the independent birth-death instantiation, each coordinate $i \in \{1,\ldots,S\}$ undergoes constant-rate birth ($+1$ at rate $k_i^+$) and linear-rate death ($-1$ at rate $k_i^- n_i$). Setting $k_i^- = 1$ and $k_i^+ = \mu_i = \mathbb{E}_{\mathcal{D}}[n_i]$ preserves empirical per-gene means throughout the forward trajectory and drives the marginal to an analytic product-Poisson stationary distribution $\pi(\mathbf{n}) = \prod_i \operatorname{Pois}(\mu_i)(n_i)$. Solving the resulting first-order PGF PDE by characteristics yields the exact forward transition kernel:

$$\overrightarrow{q}(\mathbf{n}_t \mid \mathbf{n}_0) = \prod_{i=1}^{S} \left[\operatorname{Bin}(n_{0,i}, \beta_{t,i}) * \operatorname{Pois}\!\left(\mu_i(1 - \beta_{t,i})\right)\right](n_{t,i}), \quad \beta_{t,i} = e^{-k_i^- t}$$

Physically, the noisy count at time $t$ is the sum of surviving initial counts drawn from a Binomial distribution with survival probability $\beta_{t,i}$ and newly created counts drawn from an independent Poisson distribution. Because this kernel is closed-form, the Markov bridge $B(\mathbf{n}_s \mid \mathbf{n}_0, \mathbf{n}_t)$ between any two time steps is also analytic, enabling exact forward-filtering backward-sampling (FFBS) on arbitrary time grids: at each reverse step, the model predicts a clean count vector from $Q_\theta$ and samples the preceding noisy state from the exact bridge without relying on large-volume continuous diffusion approximations.

**2. Spectral Terminal-Time Calibration: data-driven selection of $T_O$ without a validation sweep**

Choosing the forward terminal time $T$ usually requires expensive validation sweeps: too small a $T$ leaves substantial discrepancy from the stationary prior, whereas too large a $T$ wastes reverse sampling steps. From the exact PGF solution of the birth-death CRN with $k_i^- = 1$, every factorial cumulant of order $m \geq 2$ decays exponentially as $e^{-mt}$. In particular, the second factorial cumulant—the excess covariance matrix $\Psi_{t,ij} = \operatorname{Cov}(n_i(t), n_j(t)) - \delta_{ij}\mathbb{E}[n_i(t)]$, which measures correlations and overdispersion relative to independent Poisson statistics—decays cleanly as $\Psi_t = e^{-2t}\Psi_0$.

The authors match the strongest positive normalized excess-covariance mode $\sigma_1$ (the largest generalized eigenvalue of $\Psi_0 \mathbf{w} = \sigma \widehat{\boldsymbol{\mu}}_0 \mathbf{w}$) against the finite-sample product-Poisson null fluctuation threshold given by the Marchenko-Pastur edge $\sigma_{\mathrm{noise}} = (1 + \sqrt{S/N})^2 - 1$, yielding a closed-form terminal time:

$$T_O = \frac{1}{2} \log \frac{\sigma_1}{\sigma_{\mathrm{noise}}} \quad (\sigma_1 > \sigma_{\mathrm{noise}})$$

At $t = T_O$, the dominant second-order correlation and overdispersion signal becomes indistinguishable from finite-sample Poisson noise. On the human heart scRNA-seq training split, this rule automatically outputs $T_O = 5.20$ with zero validation sweeps.

**3. Marginally Tilted Reverse Proposal: steering a frozen generator toward rare target marginals before particle reweighting**

When conditioning a frozen unconditional generator on a rare subpopulation (such as cardiac neuronal cells), standard SMC steering proposes most particles outside the target region, causing importance weights to collapse onto a handful of trajectories. Using endpoint tilting, replacing the clean-state prior leaves the forward kernel and Markov bridge unchanged and merely reweights the clean-state posterior. For high-dimensional gene counts, the learned posterior factorizes across coordinates given the full noisy vector, $\widehat{Q}_\theta(\mathbf{n}_0 \mid \mathbf{n}_t, t) = \prod_i Q_{\theta,i}(n_{0,i} \mid \mathbf{n}_t, t)$ (which still generates correlated joint endpoints after marginalizing over $\mathbf{n}_t$).

At every reverse step, CRNDiff tilts each coordinate factor with a tempered one-dimensional marginal density ratio:

$$\widehat{Q}_\theta^{\,\mathrm{tilt}}(\mathbf{n}_0 \mid \mathbf{n}_t, t) = \prod_{i=1}^{S} \frac{u_i(n_{0,i}) \, Q_{\theta,i}(n_{0,i} \mid \mathbf{n}_t, t)}{\sum_m u_i(m) \, Q_{\theta,i}(m \mid \mathbf{n}_t, t)}, \qquad u_i(n_i) = \left(\frac{\mathcal{D}_{R,i}(n_i)}{\mathcal{D}_{\theta,i}(n_i)}\right)^\tau$$

Here $\mathcal{D}_{R,i}$ and $\mathcal{D}_{\theta,i}$ are smoothed per-gene histograms estimated from target training cells and 20,000 unconditional generator samples, respectively, and $\tau \in (0, 1]$ tempers the tilt ($\tau=0.4$ for abundant endothelial cells and a more conservative $\tau=0.2$ for myeloid and neuronal cells to prevent variance from sparse histograms). Marginal tilting shifts the proposal mass toward the target support without retraining, though Proposition 3.1 proves that targets with identical one-dimensional marginals induce identical tilted proposals and therefore still require joint correction.

**4. Residual Discriminator & FK Steering: correcting remaining joint mismatch while preserving genealogical diversity**

To resolve joint dependencies missed by marginal tilting, CRNDiff fits a gradient-boosted decision tree (GBDT) residual discriminator $r_\phi(\mathbf{n})$ separating real target training cells ($\mathcal{D}_R$) from samples drawn by the marginally tilted proposal ($\mathcal{D}_\theta^{\,\mathrm{tilt}}$), using the top 256 most discriminative genes in log-CP10K space (192 for the reference neuronal discriminator). Under equal class priors, the optimal classifier odds $\rho_\phi(\mathbf{n}) = r_\phi(\mathbf{n}) / (1 - r_\phi(\mathbf{n}))$ estimate the residual joint density ratio $\mathcal{D}_R(\mathbf{n}) / \mathcal{D}_\theta^{\,\mathrm{tilt}}(\mathbf{n})$.

Along a $K=32$-step tilted reverse chain with $M = 2n_{\mathrm{out}}$ particles, intermediate Feynman-Kac potentials $\widehat{\psi}_j(\mathbf{n}_{t_j})$ are estimated by averaging $\rho_\phi$ over $J=16$ clean-state draws from the tilted posterior. Incremental weights $G_j = \widehat{\psi}_{j-1}/\widehat{\psi}_j$ telescope along each lineage to the exact endpoint ratio $\rho_\phi(\mathbf{n}_0)$, while systematic resampling triggers whenever $\mathrm{ESS}/M < 0.5$ (with a minimum two-step gap), followed by a terminal weighted draw of $n_{\mathrm{out}}$ cells. Because marginal tilting has already closed most of the gap between the proposal and the rare target, residual weights remain far less concentrated than in standard FK steering, preserving substantially higher ancestor diversity.

### A Worked Example
A controlled 2D eight-component count mixture on $\{0,\ldots,63\}^2$ isolates the roles of both steering stages. Four abundant axis components each carry $24.5\%$ mass, while four rare diagonal components $\{c_1, c_3, c_5, c_7\}$ carry $0.5\%$ each; the target places equal mass on $\{c_1, c_5\}$ ($1\%$ total training mass), whereas the distractor pair $\{c_3, c_7\}$ shares the exact same one-dimensional marginals. Marginal tilt alone places particles across all four rare components because it cannot separate matched-marginal pairs. Standard FK steering ($M=10^4$, $n_{\mathrm{out}}=10^3$) concentrates onto $\{c_1, c_5\}$ but suffers severe lineage collapse, dropping genealogical diversity `Anc.` to $0.116$ with energy distance `ED` $= 0.255$ and mean marginal TV `mTV` $= 0.352$. Combining both stages in tilted FK steering drives `ED` down to $0.036$, cuts `mTV` to $0.117$, and boosts `Anc.` to $0.875$ (approaching the i.i.d. reference of $1.000$).

### Loss & Training
The posterior $Q_\theta$ is a 3-layer Transformer encoder (width 128, 4 attention heads) performing self-attention across 2,000 highly variable gene tokens, with scaled/log-count features, gene embeddings, and a time MLP feeding per-gene categorical heads over counts $0,\ldots,512$ (input counts are capped at 512). Training samples $\mathbf{n}_0 \sim \mathcal{D}$, $t \sim \mathcal{U}(0, T_O]$, and $\mathbf{n}_t \sim \overrightarrow{q}_t(\cdot \mid \mathbf{n}_0)$, minimizing per-gene negative log-likelihood $-\sum_i \log Q_{\theta,i}(n_{0,i} \mid \mathbf{n}_t, t)$ using AdamW (learning rate $2 \times 10^{-3}$, weight decay $10^{-4}$, 500-step warmup with cosine decay), batch size 384, 20,000 steps, and EMA decay 0.999, selecting checkpoints by validation loss. Each GBDT residual discriminator uses learning rate 0.06, up to 180 trees, 31 leaves, $L_2 = 1.0$, and early stopping on a 15% internal split.

## Key Experimental Results

### Main Results
On the adult human heart scRNA-seq atlas (8:1:1 split, 2,000 highly variable genes), CRNDiff is evaluated against scVI, scANVI, CFGen, and MDLM across three target populations of decreasing abundance: endothelial (80,463 training cells), myeloid (18,422), and rare neuronal (3,168). Metrics report external CellTypist purity, raw-count per-gene Wasserstein-1 distance ($W_1$), log-CP10K squared MMD ($\mathrm{MMD}^2$), and mean-expression Pearson correlation (PCC), averaged across three independently trained models.

| Target Population (Train Cells) | Method | Purity $\uparrow$ | $W_1$ $\downarrow$ | $\mathrm{MMD}^2$ $\downarrow$ | PCC $\uparrow$ |
|---|---|---|---|---|---|
| Endothelial (80,463) | Real cells | 0.944 | 0.011 | 0.0001 | 1.000 |
| Endothelial (80,463) | **CRNDiff** | **0.906** $\pm .005$ | **0.064** $\pm .003$ | **0.0011** $\pm .0001$ | **0.998** $\pm .000$ |
| Endothelial (80,463) | MDLM | 0.898 $\pm .026$ | 0.078 $\pm .029$ | 0.0058 $\pm .0010$ | 0.991 $\pm .003$ |
| Endothelial (80,463) | scANVI | 0.857 $\pm .016$ | 0.079 $\pm .007$ | 0.0016 $\pm .0001$ | 0.997 $\pm .000$ |
| Endothelial (80,463) | CFGen | 0.797 $\pm .009$ | 0.102 $\pm .001$ | 0.0036 $\pm .0000$ | 0.993 $\pm .000$ |
| Endothelial (80,463) | scVI | 0.423 $\pm .014$ | 0.241 $\pm .004$ | 0.0516 $\pm .0002$ | 0.862 $\pm .001$ |
| Myeloid (18,422) | Real cells | 0.929 | 0.037 | 0.0003 | 0.999 |
| Myeloid (18,422) | **CRNDiff** | **0.886** $\pm .014$ | **0.110** $\pm .017$ | **0.0032** $\pm .0010$ | **0.987** $\pm .005$ |
| Myeloid (18,422) | MDLM | 0.840 $\pm .072$ | 0.147 $\pm .012$ | 0.0060 $\pm .0027$ | 0.979 $\pm .014$ |
| Myeloid (18,422) | CFGen | 0.625 $\pm .027$ | 0.217 $\pm .011$ | 0.0052 $\pm .0003$ | 0.982 $\pm .001$ |
| Myeloid (18,422) | scANVI | 0.625 $\pm .018$ | 0.196 $\pm .009$ | 0.0056 $\pm .0008$ | 0.981 $\pm .004$ |
| Myeloid (18,422) | scVI | 0.482 $\pm .040$ | 0.268 $\pm .002$ | 0.0190 $\pm .0004$ | 0.919 $\pm .002$ |
| Neuronal (3,168, rare) | Real cells | 0.982 | 0.031 | 0.0019 | 0.993 |
| Neuronal (3,168, rare) | **CRNDiff** | **0.971** $\pm .012$ | **0.051** $\pm .003$ | **0.0102** $\pm .0018$ | **0.956** $\pm .005$ |
| Neuronal (3,168, rare) | MDLM | 0.784 $\pm .063$ | 0.059 $\pm .011$ | 0.0120 $\pm .0030$ | 0.944 $\pm .019$ |
| Neuronal (3,168, rare) | CFGen | 0.734 $\pm .004$ | 0.063 $\pm .003$ | 0.0130 $\pm .0003$ | 0.943 $\pm .006$ |
| Neuronal (3,168, rare) | scVI | 0.535 $\pm .073$ | 0.074 $\pm .003$ | 0.0394 $\pm .0062$ | 0.781 $\pm .037$ |
| Neuronal (3,168, rare) | scANVI | 0.269 $\pm .019$ | 0.079 $\pm .003$ | 0.0478 $\pm .0027$ | 0.719 $\pm .021$ |

In downstream 11-class multinomial logistic regression where generated cells replace real training cells for the three target classes, CRNDiff attains the highest Macro $F_1$ ($0.941 \pm 0.001$ vs. $0.951 \pm 0.002$ for all-real training) and leads all generative baselines on myeloid $F_1$ ($0.943$) and rare neuronal $F_1$ ($0.915$, compared to $0.711$ for MDLM and $0.457$ for scANVI).

### Ablation Study
Ablating marginal tilt, untilted FK steering, and full tilted FK steering on the same frozen reference CRNDiff generator (means and standard deviations over 3 sampling runs; combining Tables 6 and 7):

| Target Population | Config | Purity $\uparrow$ | $W_1$ $\downarrow$ | $\mathrm{MMD}^2$ $\downarrow$ | PCC $\uparrow$ | Anc. $\uparrow$ | $\mathrm{ESS}_{\mathrm{pre}}/M$ $\uparrow$ |
|---|---|---|---|---|---|---|---|
| Endothelial | Marginal tilt | 0.682 $\pm .000$ | 0.061 $\pm .002$ | 0.0055 $\pm .0002$ | 0.994 $\pm .000$ | — | — |
| Endothelial | FK steering | **0.909** $\pm .007$ | **0.043** $\pm .009$ | **0.0005** $\pm .0003$ | **0.999** $\pm .000$ | 0.300 $\pm .004$ | 0.379 $\pm .017$ |
| Endothelial | Tilted FK steering | 0.906 $\pm .002$ | 0.058 $\pm .002$ | 0.0010 $\pm .0001$ | 0.998 $\pm .000$ | **0.533** $\pm .005$ | **0.469** $\pm .010$ |
| Myeloid | Marginal tilt | 0.137 $\pm .004$ | 0.297 $\pm .002$ | 0.0504 $\pm .0011$ | 0.764 $\pm .008$ | — | — |
| Myeloid | FK steering | **0.889** $\pm .016$ | **0.115** $\pm .038$ | 0.0064 $\pm .0048$ | 0.987 $\pm .007$ | 0.059 $\pm .005$ | 0.051 $\pm .007$ |
| Myeloid | Tilted FK steering | 0.879 $\pm .019$ | 0.131 $\pm .007$ | **0.0045** $\pm .0029$ | **0.991** $\pm .008$ | **0.112** $\pm .010$ | **0.147** $\pm .004$ |
| Neuronal (rare) | Marginal tilt | 0.063 $\pm .005$ | 0.131 $\pm .007$ | 0.0588 $\pm .0003$ | 0.629 $\pm .003$ | — | — |
| Neuronal (rare) | FK steering | **0.990** $\pm .005$ | 0.062 $\pm .009$ | 0.0179 $\pm .0105$ | 0.923 $\pm .043$ | 0.013 $\pm .003$ | 0.022 $\pm .009$ |
| Neuronal (rare) | Tilted FK steering | 0.984 $\pm .002$ | **0.053** $\pm .001$ | **0.0118** $\pm .0003$ | **0.954** $\pm .001$ | **0.045** $\pm .004$ | **0.053** $\pm .002$ |

### Key Findings
- **Purity gains widen as target abundance drops**: Relative to the strongest baseline on each population, CRNDiff's mean purity margin expands from $+0.008$ (endothelial) to $+0.046$ (myeloid) and $+0.187$ (rare neuronal, where CRNDiff reaches $0.971$ vs. real-cell reference $0.982$).
- **Both steering stages are essential, especially for genealogical diversity**: Marginal tilt alone fails to recover high-dimensional joint structure (purity $0.137$ on myeloid and $0.063$ on neuronal). Adding residual FK correction over the tilted proposal consistently improves distinct-ancestor diversity `Anc.` across all targets (more than $3\times$ higher on neuronal cells: $0.045$ vs. $0.013$) and median pre-resampling ESS, while delivering better $W_1$, $\mathrm{MMD}^2$, and PCC on the rare neuronal target.
- **Tempering $\tau$ prevents small-sample ratio blow-up**: Applying full untempered ratios ($\tau=1.0$) severely degrades distributional distances across every target (for example, myeloid $W_1$ jumps from $0.131$ to $0.839$ and purity drops to $0.322$); conservative tempering ($\tau=0.2$) stabilizes estimation on rare classes.
- **Unconditional dispersion limits remain generator-side**: In unconditional evaluation (Table 9), CRNDiff achieves the lowest sliced-$W_1$ ($0.0234$) and closest detected-gene CV ($0.582$ vs. $0.593$ test), but its median Fano factor ($2.403$ vs. $2.953$) and library-size CV ($1.363$ vs. $1.412$) remain below real cells—confirming that inference-time steering selects within the learned count support rather than repairing generator underdispersion.
- **Stronger rare-target trade-off than other frozen-generator steering methods**: On rare neuronal cells, Best-of-$N$ reaches only $0.604$ purity even at a $16\times$ candidate budget, while value-guided resampling at $\gamma=4$ achieves $0.968$ purity at the cost of degrading all three distributional metrics; tilted FK steering attains higher purity ($0.984$) and lower $W_1$ ($0.053$) without fine-tuning.

## Highlights & Insights
- **Unified CRN and PGF formulation for count diffusion**: Viewing birth-death noising as a special case of stochastic CRNs connects diffusion modeling to Doi-Peliti generating functions and exact factorial-cumulant hierarchies. Its elegance lies in yielding a closed-form Marchenko-Pastur spectral criterion for the terminal time $T_O$, turning a statistical-physics diagnostic into a sweep-free scheduling rule.
- **Decoupled marginal-tilt + residual-FK steering for rare regimes**: Rather than forcing an SMC particle filter to bridge a steep density ratio from an unconditional prior in one leap, CRNDiff exploits coordinate-wise posterior factorization to absorb marginal shift analytically before letting a lightweight GBDT discriminator correct only the residual joint mismatch, mitigating particle lineage collapse on a frozen backbone.
- **Transferable ideas**: Excess-covariance calibration against the Marchenko-Pastur floor transfers cleanly to other count-valued scientific domains (spatial transcriptomics, scATAC-seq, photon counts, event-count streams), and the two-stage tilted FK sampler applies to any discrete or continuous diffusion model with factorized clean-state posteriors targeting rare subdistributions.

## Limitations & Future Work
- **Author-acknowledged limitations**: The terminal-time rule calibrates only second-order excess covariance and does not bound higher-order dependence or full distributional convergence to $\pi$. Finite-particle variance, histogram ratio noise, and residual discriminator bias affect purity-fidelity trade-offs, and inference-time steering cannot fix the unconditional generator's lower library-size variability and median Fano factor.
- **Modeling and experimental scope**: The current instantiation uses only independent monomolecular birth-death reactions and caps scRNA-seq input counts at 512, truncating extreme high-expression tails. On neuronal differential-expression rankings (Table 4), CRNDiff's top-100 marker overlap ($0.820$) and 2,000-gene Spearman correlation ($0.8355$) trail MDLM ($0.842$) or CFGen ($0.8735$), and real-world biological evaluation is limited to a single heart atlas dataset.
- **Future directions**: Extending the forward process to coupled reaction channels (conversion, branching, or catalytic interactions) that preserve tractable bridges could capture gene co-expression and overdispersion natively, while uncapped parametric count heads (e.g., negative binomial mixtures) could address Fano-factor underdispersion.

## Related Work & Insights
- **vs Blackout Diffusion / CountsDiff**: Prior pure-death or thinning count diffusion models collapse states toward zero counts; CRNDiff uses a mean-preserving birth-death CRN converging to a product-Poisson stationary law, embedded in a broader reaction-network framework with closed-form bridges and spectral $T_O$ calibration.
- **vs Count Bridges / Count-FM**: Both employ birth-death jump processes on integer lattices, focusing primarily on the bridge or flow-matching dynamics themselves; CRNDiff extends this line with PGF factorial-cumulant diagnostics and two-stage tilted FK inference-time steering tailored to rare subpopulations.
- **vs Twisted Diffusion Sampling / Standard FK Steering**: Conventional SMC steering samples from an untilted unconditional proposal, which suffers severe weight concentration and genealogical collapse on rare targets; CRNDiff adapts the proposal via tempered marginal tilting first, raising ESS and ancestor diversity while keeping the same formal target distribution.
- **vs scVI / scANVI / CFGen / MDLM**: scVI, scANVI, and CFGen operate in continuous latent spaces with count decoders (often drawing test library sizes externally), and MDLM treats counts as unordered masked tokens requiring conditional fine-tuning; CRNDiff models counts natively, generates library sizes directly, and serves multiple subpopulations from a single frozen unconditional generator.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cohesive synthesis of stochastic CRNs, PGF factorial-cumulant diagnostics, and two-stage tilted FK steering for rare count subpopulations.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong controlled synthetic diagnostics, multi-abundance scRNA-seq benchmarks, downstream classification, marker preservation, and thorough particle/tempering ablations, though biological validation covers only one tissue atlas.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp mathematical exposition, transparent scope caveats, and thorough appendix documentation of hyperparameters and protocols.
- Value: ⭐⭐⭐⭐☆ High practical and conceptual value for count-native generative modeling in computational biology and inference-time rare-mode steering.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Neural Petri flows for chemical reactions](neural_petri_flows_for_chemical_reactions.md)
- [\[ICML 2026\] CountsDiff: A Diffusion Model on the Natural Numbers for Generation and Imputation of Count-Based Data](../../ICML2026/computational_biology/countsdiff_a_diffusion_model_on_the_natural_numbers_for_generation_and_imputatio.md)
- [\[NeurIPS 2025\] Beyond Chemical QA: Evaluating LLM's Chemical Reasoning with Modular Chemical Operations](../../NeurIPS2025/computational_biology/beyond_chemical_qa_evaluating_llms_chemical_reasoning_with_modular_chemical_oper.md)
- [\[AAAI 2027\] MolREA: Reaction-Effect Augmented Molecular Representation Learning for Property Prediction](../../AAAI2027/computational_biology/molrea_reaction-effect_augmented_molecular_representation_learning_for_property_.md)
- [\[CVPR 2026\] Hyperbolic Busemann Neural Networks](../../CVPR2026/computational_biology/hyperbolic_busemann_neural_networks.md)

</div>

<!-- RELATED:END -->

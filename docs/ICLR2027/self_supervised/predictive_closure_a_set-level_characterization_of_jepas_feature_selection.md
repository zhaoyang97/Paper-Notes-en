---
title: >-
  [Paper Note] Predictive Closure: A Set-Level Characterization of JEPA’s Feature Selection
description: >-
  [ICLR 2027][Self-Supervised Learning][JEPA] Reformulates JEPA's objective as selecting a feasible feature set with maximal predictive information (predictive closure), showing that unpredictable features can be retained via cross-subsidization and that representations can be steered indirectly.
tags:
  - ICLR 2027
  - Self-Supervised Learning
  - JEPA
  - Predictive Closure
  - Feature Selection
date: 2026-12-19
content_hash: bc7e3ca5c0015f10
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/self_supervised/predictive_closure_a_set-level_characterization_of_jepas_feature_selection/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/self_supervised/predictive_closure_a_set-level_characterization_of_jepas_feature_selection/) for clean math rendering, diagrams, and cross-venue search.

# Predictive Closure: A Set-Level Characterization of JEPA’s Feature Selection

**Conference**: ICLR 2027  
**arXiv**: [2610.27364](https://arxiv.org/abs/2610.27364)  
**OpenReview**: [https://openreview.net/forum?id=8rftN5ad3o](https://openreview.net/forum?id=8rftN5ad3o)  
**Code**: [https://github.com/Mosh0110/predictive-closure](https://github.com/Mosh0110/predictive-closure)  
**Area**: Self-Supervised Learning  
**Keywords**: joint-embedding predictive architecture, predictive closure, feature selection, predictive information, indirect representation steering  
**Web**: [https://en.papernotes.org/ICLR2027/self_supervised/predictive_closure_a_set-level_characterization_of_jepas_feature_selection/](https://en.papernotes.org/ICLR2027/self_supervised/predictive_closure_a_set-level_characterization_of_jepas_feature_selection/)  

## TL;DR
This paper reformulates JEPA's training objective as selecting a "predictive closure"—a feasible feature set maximizing mutual information between its current and next values under the latent capacity constraint—showing that unpredictable features can still be retained when they help predict partner features and that targeting one feature via auxiliary reconstruction or predictor side information can indirectly steer its partners.

## Background & Motivation
Joint-embedding predictive architectures (JEPAs) learn world models by predicting the latent representation of the next observation from the current one. Unlike reconstruction-based autoencoders, JEPA does not require the latent vector to recover the full input, so when an observation carries more information than fits in the latent, the encoder inevitably omits some features. Because the encoder determines both the predictor's input and its target, what JEPA actually chooses to encode remains opaque—a critical issue for downstream planning, since omitted features cannot inform decisions no matter how accurate latent prediction becomes.

Prior characterizations of JEPA's feature selection operate at the individual-feature level, describing JEPA as favoring slow features (Sobal et al., 2022; Karmann et al., 2026), encoding individually predictable features (Littwin et al., 2024; Enigma Team, 2026), or discarding unpredictable exogenous control cues such as a randomly changing traffic light (Pendharkar, 2026). That per-feature ranking view implicitly assumes features evolve independently and overlooks cross-feature predictive relationships. In practice, even if a traffic light's next color is unpredictable, its current color determines whether a waiting cyclist will ride or stop next; dropping the light therefore incurs a prediction error on the cyclist. Reasoning one feature at a time becomes circular: what is useful to encode depends on what must be predicted, while what must be predicted depends on what is encoded.

To resolve this circularity, the paper shifts the unit of analysis from single features to entire feature sets. **Core idea: under a regularization-enforced fixed latent entropy, minimizing JEPA's prediction loss is equivalent to maximizing the temporal mutual information (predictive information) of the represented feature set—its predictive closure—reducing feature selection to a set-level tradeoff between aleatoric uncertainty and predictive leakage.**

## Method

### Overall Architecture
Rather than proposing a new JEPA architecture, this paper develops an information-theoretic framework that maps JEPA's training objective to set-level feature selection and derives testable predictions for both natural selection dynamics and active representation steering. The framework proceeds in three steps: it first reformulates squared latent prediction loss under fixed-entropy regularization into maximizing predictive information over feasible feature sets (predictive closure); it then decomposes that objective into aleatoric uncertainty and predictive leakage to predict cross-subsidization, set switching, and feasibility dependence; finally, it extends the decomposition to auxiliary objectives and predictor side information, yielding indirect steering mechanisms verified via probing on controlled CIFAR-10 collage sequences.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Consecutive observations (Xt, Xt+1)<br/>and JEPA loss L_pred + λR"] --> B["Predictive Closure Reformulation<br/>Maximize I_pred(S) under fixed latent entropy"]
    B --> C["Uncertainty & Predictive Leakage Decomposition<br/>Minimize aleatoric uncertainty + predictive leakage"]
    C -->|natural training| D["Set-Level Selection Predictions<br/>Cross-subsidization / Set switching / Feasibility"]
    C -->|active intervention| E["Indirect Representation Steering<br/>Auxiliary reconstruction / Predictor side info"]
    D --> F["Controlled CIFAR-10 collage sequences<br/>Frozen-latent MLP probe verification"]
    E --> F
```

### Key Designs

**1. Predictive Closure Reformulation: turning latent prediction loss into set-level mutual information maximization**

To move beyond per-feature ranking, the authors formalize a feature as a scalar mapping of an observation and define it as represented when a perturbation-tolerant reader can recover its value from the latent. Regularizers such as SIGReg constrain every encoder's marginal latent distribution to a shared target distribution $P$, fixing its Shannon entropy $H(P)$. A feature set $S$ is called feasible when some encoder represents all features in $S$ and the joint entropy of its values equals $H(P)$.

Under an isotropic Gaussian conditional prediction-error assumption, minimizing expected squared prediction error at fixed marginal entropy is strictly equivalent to minimizing the conditional entropy of the next latent, and thus maximizing the mutual information between consecutive latents. Because an encoder's latent and its complete recoverable feature set $S(f)$ determine one another, an ideally trained encoder $f^\star$ selects a feasible set maximizing predictive information:

$$
S^{\star} \coloneqq S(f^{\star}) \in \operatorname*{arg\,max}_{S\ \mathrm{feasible}} I\bigl(Y_{t}(S); Y_{t+1}(S)\bigr)
$$

The authors term this optimal set the predictive closure—the feasible set most "closed under prediction." Without the Gaussian assumption, minimizing prediction loss still maximizes a lower bound on mutual information. When features evolve independently with equal entropy, the objective decomposes additively and reduces to earlier per-feature ranking; once features have cross-step dependencies, predictive information becomes non-modular, so a feature's marginal value depends on which partners accompany it in the set.

**2. Uncertainty & Predictive Leakage Decomposition: splitting set quality into two interpretable costs**

Using the definition of conditional mutual information and the fact that $Y_t(S)$ is determined by $X_t$, maximizing predictive information over feasible sets is rewritten as minimizing the sum of two nonnegative costs:

$$
S^{\star} \in \operatorname*{arg\,min}_{S\ \mathrm{feasible}} \Bigl[ \underbrace{H\bigl(Y_{t+1}(S) \mid X_{t}\bigr)}_{\text{aleatoric uncertainty}} + \underbrace{I\bigl(X_{t}; Y_{t+1}(S) \mid Y_{t}(S)\bigr)}_{\text{predictive leakage}} \Bigr]
$$

Aleatoric uncertainty measures how unpredictable the set's next values remain even given the full current observation $X_t$. Predictive leakage measures how much information in $X_t$ predicts the set's next values beyond what the set's own current values $Y_t(S)$ capture, dropping to zero when the set is self-contained for predicting its future.

This single equation unifies prior empirical observations: sequence-constant backgrounds and fixed visual patterns add zero to both terms and easily dominate the latent; independently resampled backgrounds or a noisy TV add pure aleatoric uncertainty without reducing leakage and are discarded; slow features change little across one step and therefore incur minimal cost.

**3. Set-Level Selection Predictions: three phenomena invisible to per-feature views**

Balancing aleatoric uncertainty against predictive leakage yields three testable predictions when features interact. First, **cross-subsidization**: an unpredictable feature adds its own aleatoric uncertainty, but if its current value strongly predicts other represented features' next values, the resulting drop in predictive leakage subsidizes its cost and keeps it in the latent.

Second, **set switching**: when two disjoint, internally predictive sets compete for limited latent capacity, strengthening predictive links inside one set lowers its total cost until it displaces the competing set entirely, even though the competing set's own dynamics never changed. Third, **feasibility dependence**: optimization compares only feasible sets that fit within $H(P)$. Enlarging a highly predictive cycle past latent capacity forces any feasible subset to omit part of the cycle, creating heavy predictive leakage across broken links so that a smaller competing set that fits intact can overtake it.

**4. Indirect Representation Steering: leveraging predictive partners via auxiliary loss or side information**

Because selection acts on sets, intervening on a single feature propagates to its predictive partners. Adding an **auxiliary reconstruction objective** for feature $C$ effectively locks $C$ into the predictive closure; to minimize the remaining cost, the encoder also pulls in partners $D$ whose current values help predict $C$'s future or whose future values $C$ helps predict, at the expense of competing sets.

Alternatively, supplying **predictor side information** $U_t$ directly to the predictor (without requiring the predictor to forecast $U_{t+1}$) conditions both terms of the decomposition on $U_t$, reducing a set's cost by $I(U_t; Y_{t+1}(S) \mid Y_t(S))$. When $U_t$ is extracted from $X_t$, aleatoric uncertainty is unchanged and the entire gain comes from eliminating predictive leakage; when $U_t$ is external (such as an agent's action), it can also reduce aleatoric uncertainty. Consequently, action-conditioned JEPA naturally favors features the agent impacts (and their partners), and practitioners can steer representations indirectly—targeting a predictive partner when no direct loss can be written for the desired feature.

### A Worked Example
Consider the paper's opening traffic-light-and-cyclist scenario under tight latent capacity, comparing two candidate sets: keeping the traffic light versus dropping it. Between $t$ and $t+1$, the light changes color uniformly at random, so including the light adds a fixed 1 bit of aleatoric uncertainty. In the next step, however, whether the cyclist rides or stops depends directly on the current light color. Dropping the light leaves the predictor blind to the cause of the cyclist's motion, incurring high predictive leakage on the cyclist; keeping the light pays 1 bit of aleatoric uncertainty but eliminates that leakage. Whenever the leakage reduction on the cyclist (and any other controlled features) outweighs the light's 1-bit randomness cost, the set containing the light achieves a lower total sum and JEPA retains the unpredictable light.

### Loss & Training
All experiments train an end-to-end JEPA from scratch using a weighted sum of latent prediction loss and SIGReg distribution regularization:

$$
\mathcal{L}_{\mathrm{JEPA}} = (1 - r)\,\mathbb{E}\left\|g(f(X_t)) - f(X_{t+1})\right\|_2^2 + r\,\mathcal{L}_{\mathrm{SIGReg}}(f(X_t))
$$

The default setting uses $r = 0.10$ (0.9 prediction, 0.1 SIGReg with 1,024 random projections) and intentionally restricts the main latent to 3 dimensions so that synthetic CIFAR-10 collage sequences exceed capacity and force competition. The encoder consists of four $3\times 3$ Conv/ReLU/$2\times 2$ MaxPool blocks (32, 64, 128, 256 channels) plus a $4096 \to 1024 \to 3$ GELU projection head, shared across frames with gradients flowing through both prediction branches (no stop-gradient). Predictors are $3 \to 16 \to 16 \to 3$ GELU MLPs (6 inputs when side information is concatenated from a separate identically structured side encoder trained solely via prediction loss, with SIGReg applied only to the main latent). Auxiliary reconstruction adds $\beta \mathcal{L}_{\mathrm{recon}}^{C}$ using a $3 \to 48$ affine decoder reconstructing a $4\times 4$ average-pooled version of image $C$, discarded before probing. Models train with AdamW (cosine learning rate $10^{-3} \to 10^{-5}$) on 8-frame sequences built from 5,000 class-balanced CIFAR-10 training images, and frozen-latent MLP probes (two width-16 hidden layers) evaluate binary decoding accuracy (50% chance) on a disjoint 5,000-image test pool.

## Key Experimental Results

### Main Results
The paper validates all five theoretical predictions (three selection predictions and two steering predictions) on controlled CIFAR-10 collage sequences, and confirms in Appendix C that every trained JEPA genuinely learns temporal prediction via a binary next-observation discrimination test (choosing the actual next frame over an incompatible alternative from the same marginal distribution; 50% chance). Table 1 reports next-observation prediction accuracy (mean $\pm$ standard error over 3 seeds), and Table 2 summarizes the five controlled probe experiments (whose detailed curves and heatmaps appear in Figures 2–6).

| Experiment Setting | No Side Info Prediction (%) | No Side Info Shuffled (%) | With Side Info Prediction (%) | With Side Info Shuffled (%) |
|--------------------|-----------------------------|---------------------------|-------------------------------|-----------------------------|
| Traffic light ($q=1$) | $77.13 \pm 0.51$ | $49.97 \pm 0.43$ | — | — |
| Two pairs ($p_D=0.60$) | $88.88 \pm 0.35$ | $50.10 \pm 0.38$ | $91.27 \pm 0.19$ | $49.95 \pm 0.28$ |
| Two pairs ($p_D=0.75$) | $90.65 \pm 0.14$ | $50.27 \pm 0.23$ | $93.64 \pm 0.04$ | $50.13 \pm 0.11$ |
| Two pairs ($p_D=0.85$) | $92.22 \pm 0.08$ | $50.56 \pm 0.16$ | $95.39 \pm 0.07$ | $49.70 \pm 0.06$ |
| Two pairs ($p_D=0.95$) | $94.53 \pm 0.36$ | $49.83 \pm 0.33$ | $97.15 \pm 0.04$ | $49.59 \pm 0.07$ |
| Two pairs ($p_D=1.00$) | $96.99 \pm 0.49$ | $50.29 \pm 0.40$ | $97.96 \pm 0.13$ | $49.83 \pm 0.23$ |

| Controlled Experiment | Manipulated Variable | Core Frozen-Latent Probe Trend (50% Chance) | Alignment with Predictive Closure |
|-----------------------|----------------------|---------------------------------------------|-----------------------------------|
| Cross-subsidization (§5.1) | Light-control probability $q \in \{0, 0.25, 0.5, 0.75, 1\}$ | Light future stays uniformly random (1-bit aleatoric cost), yet light decoding rises monotonically with $q$ | Confirmed: unpredictable cue retained as leakage reduction grows |
| Set switching (§5.2) | Copy probability $p_D \in \{0.60, 0.75, 0.85, 0.95, 1\}$ for $C_t \to D_{t+1}$ | Representation shifts from $A/B$ to $C/D$ as $p_D$ increases, with matched accuracy within each pair | Confirmed: strengthening one set displaces an unchanged competitor |
| Feasibility dependence (§5.3) | Competing cycle size $N \in \{2, 4, 8, 16\}$ (fixed mean copy prob 0.93 vs 0.85) | Competing cycle accuracy drops at every $N$ increase in all 3 seeds; $A/B$ overtakes at $N=16$ | Confirmed: exceeding latent capacity induces leakage and reverses selection |
| Auxiliary reconstruction (§6.1) | Weight $\beta \in \{0, 0.0425, 0.105, 0.135, 0.36\}$ reconstructing $C$ only | Untargeted partner $D$ rises with $\beta$, nearly matching $C$ and beating $A/B$ at $\beta=0.36$ across all $p_D$ | Confirmed: locking one feature pulls in its predictive partner |
| Predictor side information (§6.2) | Supplying current $C$ via side encoder (probes read main latent only) | Partner $D$ improves for $p_D \ge 0.75$ while $C$ drops at highest $p_D$; however, $A$ rises while $B$ drops | Partially confirmed: $D$'s gain matches theory; $A/B$ split is unexplained |

### Ablation Study
Appendices D and E evaluate sensitivity to the regularization weight $r \in \{0.05, 0.10, 0.20\}$ (relative weight $\lambda \approx 0.05, 0.11, 0.25$) across all five experiments, plus worst- and best-position readouts for the cycle-size experiment:

| Config | Dimension | Key Observation | Note |
|--------|-----------|-----------------|------|
| $r=0.10$ (default) | All 5 experiments | All qualitative predictions hold consistently; $A/B$ overtakes at $N=16$ in 3/3 seeds | Main benchmark setting |
| $r=0.05$ (weak reg.) | Cycle size & others | Cross-subsidization, switching, and steering hold; $C/D$ still drops with $N$, but $A/B$ overtakes in only 1/3 seeds at $N=16$ | Endpoint reversal is less consistent under weaker distribution matching |
| $r=0.20$ (strong reg.) | Cross-subsidization & switching | Qualitative trends persist, but light-decoding gain and pair separation shrink; $C/D$ dips from $p_D=0.95$ to $1.0$ | Stronger regularization compresses prediction-driven selection gaps |
| $r=0.20, p_D=0.75$ | Auxiliary reconstruction $\beta$ | Both $C$ and $D$ decline when $\beta$ increases from $0.135$ to $0.36$ | Steering gains are not uniformly monotonic in $\beta$ |
| Worst / best position | Cycle size $N=2 \to 16$ | Both min- and max-accuracy positions favor the competing cycle at $N=2$ and $A/B$ at $N=16$ in 3/3 seeds | Rules out mean-accuracy artifacts from outlier positions |

### Key Findings
- **Predictive usefulness rescues unpredictable cues**: In the traffic-light setup, each image's marginal persistence stays fixed at $0.5$ across all $q$ and the light itself is completely unpredictable, yet its decodability climbs steadily with $q$. Because the light gates which image persists, this transition is nonlinear and falls outside linear-predictor analyses such as Littwin et al. (2024).
- **Capacity limits overturn raw predictability**: Even though the competing cycle maintains a higher average copy probability (0.93 vs 0.85 for $A/B$) and roughly constant total rendered pixel area (within 1.2%), scaling $N$ to 16 overflows the 3D latent and causes the cycle to lose to $A/B$ on mean, best, and worst position readouts.
- **Steering mechanisms redistribute unused capacity differently**: Strong auxiliary reconstruction cleanly lifts the entire $C/D$ pair at the expense of $A/B$, whereas predictor side information strengthens $D$ (for $p_D \ge 0.75$) and lets the main latent offload $C$ at high $p_D$, while unexpectedly splitting the $A/B$ pair ($A$ up, $B$ down), underscoring the need to audit all downstream features when steering.

## Highlights & Insights
- **Unifying JEPA's implicit bias via predictive closure**: Reducing feature selection to minimizing aleatoric uncertainty plus predictive leakage under a fixed entropy constraint explains scattered prior findings—slow features, static backgrounds, noisy TVs, and exogenous cues—within one clean formula while exposing where single-feature intuition breaks down.
- **Actionable indirect representation steering**: When a task-relevant feature is hard to supervise directly, the paper demonstrates that applying an auxiliary loss to a predictive partner—or feeding a predictive cue as side information to the predictor—can pull the target feature into the latent through JEPA's own predictive dynamics.
- **Principled lens on action-conditioned world models**: Interpreting agent actions as predictor side information directly explains why action-conditioned JEPAs prioritize features the agent can influence (and their predictive partners), suggesting practical designs such as using velocity as side information to strengthen position representations.

## Limitations & Future Work
- **Small-scale synthetic validation only**: All experiments use a 3D latent, small CNNs, and synthetic CIFAR-10 collages; as the authors note, this confirms the direction of each predicted effect, leaving the magnitude of these effects in large natural-video JEPAs (e.g., V-JEPA) open for future work.
- **Idealized theoretical assumptions**: Exact equivalence between squared prediction error and mutual information relies on isotropic Gaussian conditional errors and exact marginal distribution matching across encoders, ignoring optimization dynamics and architectural inductive biases; empirically, side information also caused $A$ and $B$ to separate in ways set-level theory does not predict.
- **Rendering and probing confounds**: In the cycle-size experiment, tile scale and grid layout still change with $N$ despite constant total area, so extraction difficulty is not fully isolated from representation cost; moreover, negative probe samples exclude the target image from all positions, measuring target presence rather than strict position binding.
- **Promising next steps**: Testing genuine action-conditioned JEPA agents on control benchmarks and extending predictive closure to account for finite-capacity optimization and encoder inductive biases.

## Related Work & Insights
- **vs Pendharkar (2026) / Sobal et al. (2022) / Enigma Team (2026)**: Earlier works characterize JEPA per feature—favoring slow or individually predictable features and discarding unpredictable cues like traffic lights; this paper proves those views hold only under independent feature evolution and fail when an unpredictable cue reduces predictive leakage for partner features.
- **vs Littwin et al. (2024) / Tang et al. (2023) / Van Assel (2026)**: Prior theoretical analyses model JEPA's selected information as a linear subspace under linear encoder/predictor and independence assumptions; predictive closure drops linearity and independence, capturing nonlinear cross-feature gating and set-level competition.
- **vs Auxiliary-objective JEPA steering (Destrade et al., 2025; Zhu et al., 2026)**: Prior work typically supervises the exact task feature to be retained; this paper shows that both auxiliary losses and predictor side information trigger set-level ripple effects, enabling indirect steering of untargeted partners while risking unintended suppression of competing features.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elevates JEPA feature selection from per-feature predictability to set-level predictive closure with strong unifying power and counterintuitive predictions.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Clean, tightly controlled synthetic tests with solid regularization sensitivity ablations, though lacking large-scale natural data or real action-conditioned control environments.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear exposition where the running traffic-light-and-cyclist example, information-theoretic decomposition, and honest appendix proofs reinforce each other seamlessly.
- Value: ⭐⭐⭐⭐⭐ Offers a sharp, practical mental model for reasoning about what JEPA world models encode and how to steer them indirectly.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Scalable Patch-Level Self-Supervised Learning](scalable_patch-level_self-supervised_learning.md)
- [\[ICLR 2026\] Bidirectional Predictive Coding](../../ICLR2026/self_supervised/bidirectional_predictive_coding.md)
- [\[NeurIPS 2026\] SPHERE-JEPA: Spherical Prediction with Homogeneous Embeddings](../../NeurIPS2026/self_supervised/sphere-jepa_spherical_prediction_with_homogeneous_embeddings.md)
- [\[ICLR 2026\] Rethinking JEPA: Compute-Efficient Video Self-Supervised Learning with Frozen Teachers](../../ICLR2026/self_supervised/rethinking_jepa_computeefficient_video_self-supervised_learning_with_frozen_teac.md)
- [\[ICLR 2027\] World Modeling Through Spectral Alignment](world_modeling_through_spectral_alignment.md)

</div>

<!-- RELATED:END -->

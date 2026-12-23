---
title: >-
  [Paper Note] Factorization Regret mediates compositional generalization in latent space
description: >-
  [ICLR 2027][Reinforcement Learning][Compositional Generalization] Introduces the Cognitive Gridworld POMDP, Factorization Regret, and Representation Classification Chains to learn latent variable interactions from sparse rewards and enable 99.3%-optimal zero-shot control in imagination.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Compositional Generalization
  - Factorization Regret
  - POMDP
date: 2026-12-19
content_hash: 0ded69d8e9c2e083
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/factorization_regret_mediates_compositional_generalization_in_latent_space/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/factorization_regret_mediates_compositional_generalization_in_latent_space/) for clean math rendering, diagrams, and cross-venue search.

# Factorization Regret mediates compositional generalization in latent space

**Conference**: ICLR 2027  
**arXiv**: [2603.27134](https://arxiv.org/abs/2603.27134)  
**OpenReview**: [https://openreview.net/forum?id=FrPuUCsKog](https://openreview.net/forum?id=FrPuUCsKog)  
**Code**: [https://github.com/johnschwarcz/CognitiveGridworld](https://github.com/johnschwarcz/CognitiveGridworld)  
**Area**: Reinforcement Learning  
**Keywords**: compositional generalization, factorization regret, POMDP, representation learning, zero-shot control  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/factorization_regret_mediates_compositional_generalization_in_latent_space/](https://en.papernotes.org/ICLR2027/reinforcement_learning/factorization_regret_mediates_compositional_generalization_in_latent_space/)  

## TL;DR
This paper introduces the Cognitive Gridworld—a stationary POMDP with parametric latent interactions—and an information-theoretic metric called Factorization Regret (FR) to explain why Echo State Networks plateau at Naive Bayes and hallucinate, then proposes Representation Classification Chains (RCC) to learn compositional embeddings from sparse binary rewards and achieve 99.3% of optimal reward in zero-shot control via imagined experience.

## Background & Motivation
Even when an agent already knows all task-relevant latent variables, generalizing to an unseen combination of them remains a fundamental barrier. In the real world, contextual variables interact to govern observations: the same level of morning sunlight means very different things about the time of day depending on the season. Prior work on compositional generalization largely examines independent feature recombination in observation space (such as drawing a green triangle after seeing a red triangle and a green circle), while existing RL and meta-learning benchmarks like Alchemy and CompoSuite expose task structure explicitly or require causal manipulation to uncover it, making it difficult to isolate the difficulty of learning latent variable interactions from spatiotemporal perception and exploration confounds.

This creates a central tension. Exact joint Bayesian inference over $C$ interacting latent variables grows exponentially as $O(R^C)$, forcing realistic agents to compress beliefs into tractable marginal belief states. Yet factorizing observation likelihoods independently across variables (Naive Bayes) discards Interaction Information at every step, causing systematic inference errors. Until now, the field lacked a minimal, analytically tractable setting that strips away spatiotemporal structure to quantify exactly how much goal-relevant information is lost when latent interactions are ignored, as well as a clear account of whether neural architectures can jointly learn both compositional interaction representations and sequential inference from sparse naturalistic feedback.

Approaching the problem from the intersection of information theory and reinforcement learning, the paper formalizes meaningful intelligence as meta-learning how to perform inference from reward in environments with compositional latent structure. **Core idea: build a parametric stationary POMDP (the Cognitive Gridworld), define Factorization Regret (FR) as the KL divergence between Optimal Joint and Naive Bayesian marginal goal beliefs to quantify interaction difficulty, and introduce gradient-decoupled Representation Classification Chains (RCC) where an RL classifier and a self-supervised generator bootstrap compositional embeddings that enable zero-shot control inside an imagined latent space.**

## Method

### Overall Architecture
The paper establishes an end-to-end framework linking information-theoretic difficulty, recurrent inference dynamics, representation learning, and zero-shot control. In the Cognitive Gridworld, pairwise interaction parameters $Z$ among $C$ context variables generate a joint likelihood tensor over binary observations, and Factorization Regret measures the cost of ignoring those interactions. A recurrent Classifier updates marginal beliefs over time to infer the goal realization; when $Z$ is unknown, it pairs with a self-supervised Generator inside a Representation Classification Chain (RCC) to learn Compositional Embeddings $\hat{\mathcal{E}}$ without sharing gradients. Finally, an offline memory-less A2C Controller uses the trained Generator to imagine preference landscapes over novel variable combinations and perform zero-shot control.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Latent Context + Observation Sequence"] --> B["Cognitive Gridworld & Factorization Regret<br/>Pairwise interactions build likelihood tensor & quantify cost"]
    B --> C["Marginal-Belief Recurrent Classifier<br/>LSTM accumulates marginal deltas for history-dependent updates"]
    C -->|"Sampled latent estimates (stop-gradient)"| D["Representation Classification Chain (RCC)<br/>SSL Generator reconstructs observations to update embeddings"]
    D -->|"Estimated interactions Ẑ"| C
    D -->|"Pre-trained Generator supplies imagined likelihoods"| E["Offline Zero-Shot Control in Imagination<br/>A2C optimizes joint policy over preference landscape"]
    E --> F["Compositional Generalization & Zero-Shot Actions"]
```

### Key Designs

**1. Cognitive Gridworld & Factorization Regret: isolating and quantifying the cost of ignoring latent interactions**

To remove spatiotemporal confounds and study latent-space compositionality directly, the paper defines the Cognitive Gridworld as a stationary POMDP. Each episode samples $C$ relevant variables from a pool $\mathcal{S}$, draws discrete realizations $\mathbf{r} \in \{1,\dots,R\}^C$ uniformly, and selects a random goal index $g$; after observing $T$ steps of $d_o$-dimensional independent binary observations $\mathbf{o}_{1:T}$, the agent must choose $a^\star = r_g$. For each observable $i$, all $C(C-1)$ pairwise interaction scalars $z_{cc'}^i$ smoothly roll the phase of a sinusoidal basis to produce vectors $\mathbf{v}_{cc'}^i$, whose outer products are broadcast via $\mathcal{B}_{cc'}$ into a $C$-order tensor and normalized with an element-wise sigmoid:

$$\ell_{\mathbf{z}^i} = \sigma\!\left(\sum_{c < c'} \mathcal{B}_{cc'}\!\left(\mathbf{v}_{cc'}^i (\mathbf{v}_{c'c}^i)^\top\right)\right), \quad C \ge 2$$

This low-rank, smooth construction ensures local similarity in latent space and consistent information across contexts while keeping Naive Bayes above chance. Comparing an Optimal Joint Bayesian observer against a Naive observer that marginalizes each observable's likelihood independently, the paper defines **Factorization Regret (FR)** at step $t$ as the KL divergence between their marginal beliefs over the goal variable:

$$\text{Factorization Regret}_t = \mathcal{D}_{\mathrm{KL}}\!\left(B_{tg}^{\mathrm{Joint}} \,\|\, B_{tg}^{\mathrm{Naive}}\right)$$

Analytically, both observers share the exact same marginal belief after a single single-observable step, yet Interaction Information already diverges in their joint posteriors and seeds marginal divergence on all subsequent steps. Whenever "trapping" joint realizations exist where Naive Bayes converges to the wrong action, expected FR grows linearly with time, establishing a principled threshold separating stimulus-bound strategies from agents that genuinely exploit latent interactions.

**2. Marginal-Belief Recurrent Classifier: forcing recurrent plasticity to encode history-dependent interaction corrections**

Because maintaining exact joint posteriors scales exponentially as $O(d_o R^C)$, the Classifier uses an LSTM that takes $[\mathbf{o}_t, Z]$ at each step and outputs only $C \times R$ marginal belief updates $\Delta B_t$, which are summed over time and passed through a softmax to produce $B_{tgr}^{\text{Net}}$. Exact marginalization of the goal variable requires summing log-likelihoods over time *before* marginalizing out non-goal variables $\mathbf{r}_{\setminus g}$ (a log-sum-exp over $\mathbf{r}_{\setminus g}$), meaning optimal marginal belief updating is non-Markovian.

This setup isolates the need for task-aligned recurrent dynamics: the LSTM must use its plastic hidden state to apply history-dependent corrections that functionally emulate joint posterior updates. When recurrent weights are frozen as in an Echo State Network (ESN), the readout collapses to nearly an affine function of observation counts for fixed $Z$ (explaining over 97% of log-belief variance), capping accuracy precisely at Naive Bayes and triggering overconfident "hallucinations" on high-FR episodes where evidence actively drives belief away from the correct action. Appendix ablations further reveal that even giving an ESN full $R^C$-dimensional joint belief outputs fails under marginal goal supervision because backpropagation multiplies gradients by a self-weighting gate $B_t^{\text{Net}}(\mathbf{r}_{\setminus g} \mid r_g)$ that starves non-goal realizations; only full joint supervision or marginal compression paired with recurrent plasticity overcomes this optimization pathology.

**3. Representation Classification Chain (RCC): gradient-decoupled bootstrapping of compositional embeddings**

When $Z$ is unknown, each latent variable $s \in \mathcal{S}$ is associated with fixed key-query Compositional Embeddings $\mathcal{E} = \{(\mathbf{k}_s^i, \mathbf{q}_s^i)\}_{i=1}^{d_o}$, with pairwise interactions given by $z_{cc'}^i = (\mathbf{k}_c^i)^\top \mathbf{q}_{c'}^i$. Ten percent of variables are held out as testing variables: training episodes contain at most one testing variable (never as the goal), whereas testing episodes consist entirely of testing variables. Testing variable embeddings therefore receive no direct goal gradient and must be learned indirectly through their interactions with training variables.

This poses a chicken-and-egg dilemma: learning embeddings requires reliable latent inference, while reliable inference requires accurate embeddings. Inspired by V-JEPA 2-AC, the Representation Classification Chain (RCC) decouples inference and representation learning into two modules that bootstrap off each other **without sharing gradients**. The Classifier consumes estimated interactions $\hat{Z}$ and samples a single terminal action $a \sim B_{Tgr}$ to receive sparse binary reward $\delta(a - r_g) \in \{0,1\}$, updating only its own weights. Concurrently, the Generator takes stop-gradient latent state samples $\hat{\mathbf{r}}$ and confidences $\hat{\mathbf{r}}_{\text{conf}}$ from the Classifier's final belief, predicts observation probabilities $\hat{P}_{\hat{Z}}(\mathbf{o} \mid \hat{\mathbf{r}})$, and minimizes a self-supervised Jeffreys divergence against the empirical trajectory frequencies $\tilde{P}(\mathbf{o})$, backpropagating gradients through $\hat{Z}$ into over-parameterized embeddings $\hat{\mathcal{E}}$ ($d_{\hat{\mathcal{E}}}=1000$ projected via $f_K, f_Q$ to $d_{\mathcal{E}}=30$ with unit-norm regularization).

**4. Offline Zero-Shot Control in Imagination: navigating preference landscapes with the pre-trained Generator**

Once Compositional Embeddings and the Generator are learned, the agent can invert the problem and treat the entire latent state $\mathbf{r}$ as its action space to control novel environments zero-shot. Given a preferred observation $\mathbf{\Omega}$, each point in latent space is assigned an intrinsic reward equal to the geometric mean likelihood of generating $\mathbf{\Omega}$:

$$\mathcal{R}(\mathbf{r}, \mathbf{\Omega}, \ell) = \exp\!\left(\frac{1}{d_o}\sum_i \bigl(\ln(\ell_{\mathbf{z}^i}(\mathbf{r}))\Omega^i + \ln(1 - \ell_{\mathbf{z}^i}(\mathbf{r}))(1 - \Omega^i)\bigr)\right)$$

Because the ground-truth likelihood $\ell$ is unknown, the agent substitutes the RCC Generator's prediction $\hat{P}_{\hat{Z}}(\mathbf{o} \mid \mathbf{r})$ and trains a simple memory-less Advantage Actor-Critic (A2C) Controller completely offline in imagined environments to optimize a joint policy $\pi(\mathbf{r} \mid \hat{Z})$ and value function $\nu(\hat{Z})$. This inverts conventional offline model-based optimization: rather than fitting an objective from a static scored dataset, the learned generative model imagines and scores observations across novel combinations so the controller can navigate directly to the optimal action without a single real-world interaction.

### Loss & Training
In Experiment 1 (known $Z$), the Classifier minimizes a power-scaled symmetrized KL divergence against the Optimal Joint Bayesian goal belief:

$$\mathcal{L}_{\text{FR}} = \left(\frac{1}{2}\mathcal{D}_{\mathrm{KL}}(B_{tg}^{\mathrm{Joint}} \,\|\, B_{tg}^{\mathrm{Net}}) + \frac{1}{2}\mathcal{D}_{\mathrm{KL}}(B_{tg}^{\mathrm{Net}} \,\|\, B_{tg}^{\mathrm{Joint}})\right)^{\alpha}, \quad \alpha = 0.5$$

In Experiment 2, the RCC trains its two modules concurrently without shared gradients: the Classifier optimizes an entropy-regularized ($\beta_1$) binary-reward cross-entropy objective $\mathcal{L}_{\text{Classifier}}$, while the Generator optimizes a reward-weighted self-supervised Jeffreys divergence $\mathcal{L}_{\text{Generator}}^\star = \frac{1/R}{d_o}\mathcal{L}_{\text{Generator}} + \frac{1 - 1/R}{\langle \delta(a - r_g)\rangle}\mathcal{L}_{\text{Generator}}^\delta + \mathcal{L}_{\text{reg}}$, stabilized by differentiable soft probability clipping ($\epsilon_{\text{clip}} = 10^{-3}$). In Experiment 3, the Controller optimizes standard A2C loss with entropy bonus $\beta_{\text{cntrl}} = 0.05$. All models use Adam with hidden size $N=1000$; default environment hyperparameters are $T=30, d_{\mathcal{E}}=30, |\mathcal{S}|=500, R=10, d_o=5, \lambda=2$.

## Key Experimental Results

### Main Results
Three progressive experiments validate how Factorization Regret governs recurrent inference, how RCC learns compositional embeddings from sparse rewards, and how imagined rollouts enable zero-shot control:

| Experiment & Setting | Metric | Ours | Baseline / Theoretical Reference | Headline Outcome |
|---|---|---|---|---|
| Exp 1: Known-$Z$ inference ($C=1$, $\text{FR}=0$) | Final-step goal accuracy ($n=5$ seeds) | Fully Trained LSTM RNN reaches Joint Bayes optimality | ESN reaches Joint Bayes optimality | Performance gap vanishes completely when FR is zero |
| Exp 1: Known-$Z$ inference ($C=2, 3$, $\text{FR}>0$) | Final-step accuracy & calibration | Fully Trained RNN reaches Joint Bayes (surpasses Naive Bayes at ep. 880) with calibrated confidence | ESN plateaus precisely at Naive Bayes with overconfident hallucinations | Relative RNN/ESN accuracy matches Joint/Naive Bayes ratio |
| Exp 2: Unknown-$Z$ compositional generalization ($C=2$, 10% test vars) | Testing-episode accuracy (all test variables) | RCC (RL Classifier + SSL Generator) generalizes cleanly for $|\mathcal{S}| \ge 250$ with FR-invariant error | Classifier-route embedding gradient (3/17 seeds stuck at 0.1 chance) | Self-supervised Generator gradients are essential for indirect embedding learning |
| Exp 3: Zero-shot control ($C=2$, $R^C=100$) | % of max ground-truth reward at 500 eps ($n=20$) | Offline A2C + RCC Generator: **99.3%** | Offline A2C + Joint Bayes oracle: **99.5%**; Online A2C: no gain | Offline training in imagination matches oracle control without real interactions |

### Ablation Study
Systematic ablations dissect belief-update format, supervision granularity, embedding gradient routing, and variable pool size:

| Ablation Config | Key Metric / Behavior | Note |
|---|---|---|
| Exp 1: Marginal update + Marginal supervision ($C=2$) | RNN optimal; ESN stuck at Naive Bayes (affine counts explain $>97\%$ log-belief variance) | Traditional ESNs swept over $\rho, \gamma, p, \lambda$ stay below Naive Bayes at $N=1000$, reaching it only at $N=8000$ |
| Exp 1: Joint update ($\mathbb{R}^{R^C}$) + Marginal supervision | ESN still saturates at Naive Bayes; RNN beats Naive Bayes but saturates with width $N$ | Marginal supervision induces self-weighting gate $B_t^{\text{Net}}(\mathbf{r}_{\setminus g}\mid r_g)$ that falls below $1/R^C$ and starves gradients |
| Exp 1: Joint update + Full joint supervision ($\mathcal{D}_{\mathrm{KL}}$) | Both ESN and RNN error decrease steadily with width $N$ toward optimality | Joint supervision is convex in logits with no gate, proving ESNs are learnability-limited rather than expressivity-limited |
| Exp 2: Embedding gradient routing (17 seeds, shuffled observables) | Generator route: 0/17 seeds at chance; Classifier route: 3/17 seeds stuck at 0.1 | Decoupled SSL gradients make compositional embedding learning substantially faster and more reliable |
| Exp 2: Generator action source & pool size $|\mathcal{S}|$ | True $r_g$ only / Naive Bayes degrade with FR; Joint Bayes generalizes from $|\mathcal{S}|=125$; RCC from $|\mathcal{S}|=250$ | Empirical phase-transition law $|\mathcal{S}_{\text{Training}}| > d_{\mathcal{E}}\frac{\sinh x}{x}$ (predicting $|\mathcal{S}|\ge 87$) holds in 92% of runs |

### Key Findings
- **High-FR experience drives generalization**: Networks trained only on low-FR steps fail to generalize to high-FR regimes, whereas networks trained strictly on high-FR steps ($\text{FR}>1$ or $>3$) learn more slowly at first but generalize rapidly across all FR bins (Appendix Fig. 18). During unconstrained training, both RNNs and ESNs unfold the low-FR region of the belief grid first, while only the Fully Trained RNN unfolds the high-FR region after crossing Naive Bayes.
- **Mechanism behind confidence-accuracy decoupling**: Agents unable to account for FR treat conditionally dependent observations as independent evidence for the goal variable, creating a disjoint below-chance peak in $P(\text{Hit})$ density and progressively worse overconfidence as $C$ and FR grow.
- **Low-rank matrix completion sets a sharp transfer threshold**: Generalizing to unobserved pairs of testing variables is a rank-$\le d_{\mathcal{E}}$ matrix completion problem corrupted by sinusoidal nonlinearity noise. Transfer emerges spontaneously once training variable diversity exceeds $|\mathcal{S}_{\text{Training}}| > d_{\mathcal{E}}\sinh(x)/x$ where $x = 2\,\mathrm{Var}(2\pi z)$.

## Highlights & Insights
- **Bridging environment statistics to neural failure modes**: Rather than treating compositional generalization as an opaque benchmark score, Factorization Regret connects classical information theory (Interaction Information and semantic information) directly to ESN plateaus and hallucination-like miscalibration, giving a clean quantitative boundary for non-trivial inference.
- **Uncovering the self-weighting gate in partial-feedback joint belief learning**: Demonstrating that even an expressive $R^C$-output ESN fails under marginal supervision—and unifying this failure with EM, Mixture-of-Experts responsibility weighting, and softmax policy-gradient plateaus—explains why matching belief compression to feedback granularity alongside recurrent plasticity is dramatically easier to optimize.
- **Transferable gradient-decoupled architecture and neuroscience hypothesis**: Decoupling sparse-reward RL inference from self-supervised generative representation learning (RCC) is directly applicable to partially observable world models and offline RL; moreover, mapping Compositional Embeddings to the Hippocampus (HPC) and FR management / imagined evaluation to the Orbitofrontal Cortex (OFC) offers a compelling unifying hypothesis for primate cognitive maps.

## Limitations & Future Work
- **Known task-relevant variable identities**: The framework assumes the agent already knows which latent variables $c \in \mathcal{C}$ are active in each episode; integrating an unsupervised latent-variable discovery method (such as VASE) is necessary to remove this assumption.
- **Abstracted spatiotemporal structure and small scale**: Observations lack temporal dynamics, and RCC plus zero-shot control are evaluated only at $C=2$ ($R^C=100$). Scaling to larger $C$ causes the Controller's joint action space to grow exponentially, and richer likelihood constructions (multi-frequency Fourier series or sparse embeddings) remain untested.
- **Narrow sequence-model coverage and model-error sensitivity**: Only LSTMs and ESNs are compared, leaving open how Transformers implement history-dependent marginal updates; likewise, how offline imagination control degrades under less accurate Generators is not systematically characterized.

## Related Work & Insights
- **vs V-JEPA 2-AC & World Models (Dreamer)**: Large-scale world models learn spatiotemporal dynamics directly from pixels, which obscures the information-theoretic bottleneck of compositional inference; this work adapts V-JEPA 2-AC's separation of representation and classification into an analytically tractable POMDP to prove compositional interactions can be learned from sparse rewards.
- **vs Disentangled Representations ($\beta$-VAE) & Compositional Benchmarks (Alchemy / CompoSuite)**: Classical disentanglement focuses on non-interfering observation-space recombination, while Alchemy and CompoSuite mix explicit structure with causal exploration; this paper isolates interfering latent-space interactions and shows non-zero FR is necessary for requiring compositional representations, while environment diversity governs actual transfer.
- **vs Neural Coding Correlation Measures ($\Delta I$ & Semantic Information)**: Expected FR mathematically coincides with $\Delta I$ for measuring the importance of neural correlations and operationalizes Kolchinsky & Wolpert's semantic information under likelihood-scrambling interventions, clarifying that Interaction Information becomes semantic only when it alters goal beliefs.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces Factorization Regret and the Cognitive Gridworld, unifying information theory, recurrent optimization pathologies, compositional transfer phase transitions, and imagined zero-shot control.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Tightly designed theory-to-experiment progression with thorough ablations and counterintuitive insights, though RCC and control experiments are limited to $C=2$.
- Writing Quality: ⭐⭐⭐⭐⭐ Sharp problem framing, disciplined prose, and unusually thorough analytical derivations and mechanism analyses in the appendices.
- Value: ⭐⭐⭐⭐☆ Provides a clean, minimal theoretical and empirical testbed for latent-space compositional generalization with lasting relevance to RL representation learning and computational neuroscience.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Latent World Models Should Plan with Distances Along the Latent Manifold](latent_world_models_should_plan_with_distances_along_the_latent_manifold.md)
- [\[ICML 2026\] Compositional Transduction with Latent Analogies for Offline Goal-Conditioned Reinforcement Learning](../../ICML2026/reinforcement_learning/compositional_transduction_with_latent_analogies_for_offline_goal-conditioned_re.md)
- [\[ICLR 2027\] Regret Analysis of Retry-Based Bandits](regret_analysis_of_retry-based_bandits.md)
- [\[ICML 2026\] COLLIE: Guiding Skill Discovery in Semantically Coherent Latent Space](../../ICML2026/reinforcement_learning/collie_guiding_skill_discovery_in_semantically_coherent_latent_space.md)
- [\[NeurIPS 2025\] Dynamics-Aligned Latent Imagination in Contextual World Models for Zero-Shot Generalization](../../NeurIPS2025/reinforcement_learning/dynamics-aligned_latent_imagination_in_contextual_world_models_for_zero-shot_gen.md)

</div>

<!-- RELATED:END -->

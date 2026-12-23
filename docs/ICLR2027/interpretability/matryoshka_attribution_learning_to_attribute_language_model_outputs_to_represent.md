---
title: >-
  [Paper Note] Matryoshka attribution: Learning to attribute language model outputs to representations and weights
description: >-
  [ICLR 2027][Interpretability][Mechanistic Interpretability] Matryoshka Attribution (MAttr) learns nested component rankings via randomized sparsity budgets and differentiable sigmoid top-k soft interchange interventions, topping the MIB leaderboard (5.6 vs. 1.95) and localizing Llama-3.1-8B-Instruct refusal to just 1% of fine-tuned weights via GRPO.
tags:
  - ICLR 2027
  - Interpretability
  - Mechanistic Interpretability
  - Circuit Localization
  - Mask Learning
date: 2026-12-19
content_hash: c9619a9656c51e5c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/matryoshka_attribution_learning_to_attribute_language_model_outputs_to_represent/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/matryoshka_attribution_learning_to_attribute_language_model_outputs_to_represent/) for clean math rendering, diagrams, and cross-venue search.

# Matryoshka attribution: Learning to attribute language model outputs to representations and weights

**Conference**: ICLR 2027  
**arXiv**: [2609.25518](https://arxiv.org/abs/2609.25518)  
**OpenReview**: [https://openreview.net/forum?id=qJYdZFEdWI](https://openreview.net/forum?id=qJYdZFEdWI)  
**Code**: [https://github.com/aryamanarora/matryoshka-attribution](https://github.com/aryamanarora/matryoshka-attribution)  
**Area**: Interpretability  
**Keywords**: Mechanistic Interpretability, Attribution Methods, Circuit Localization, Mask Learning, Parameter Attribution  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/matryoshka_attribution_learning_to_attribute_language_model_outputs_to_represent/](https://en.papernotes.org/ICLR2027/interpretability/matryoshka_attribution_learning_to_attribute_language_model_outputs_to_represent/)  

## TL;DR
This paper introduces Matryoshka Attribution (MAttr), a mask-learning method that jointly optimizes nested component rankings across all sparsities using randomized budgets $k$ and a differentiable sigmoid top-$k$ soft interchange intervention, achieving rank 1 on the official MIB leaderboard (5.6 vs. 1.95) and localizing refusal in Llama-3.1-8B-Instruct to just 1% of fine-tuned weight changes via GRPO.

## Background & Motivation
Language models carry out extensive internal computations that are never verbalized in their outputs. Whether auditing alignment, performing targeted edits, or reverse-engineering algorithmic circuits, mechanistic interpretability relies on attributing model outputs to specific internal components (attention heads, MLP neurons, SAE features) or to parameter changes induced by fine-tuning. Existing attribution methods fall into three families, each with a sharp drawback. Causal interchange interventions directly measure causal effects but require a separate forward pass per variable and scale exponentially when accounting for nonlinear interactions across components. Gradient-based methods such as Input-times-Gradient (I×G), Integrated Gradients (IG), and AttnLRP parallelize over all components in a single backward pass, yet they often fail to capture true causal importance and do not directly optimize the downstream faithfulness objective. Mask-learning approaches such as Node Pruning and DBM optimize task loss via gradient descent, but they rely on fragile $L_0$/$L_1$ sparsity penalties and straight-through or Hard Concrete gradient estimators, requiring heavy hyperparameter tuning and separate training runs for every target sparsity level.

This exposes a core tension in the interpretability toolbox: causal reliability, parallel scalability, and training simplicity rarely coexist. Gradient approximations are vulnerable to Bilodeau et al.'s impossibility result showing that complete, linear attributions can fail to outperform random guessing on counterfactual behavior. Conversely, conventional mask learners trade off faithfulness (CPR) against circuit compactness through fixed sparsity weights, and even paying a 50× compute premium to sweep multiple sparsities fails to yield strictly nested circuits.

This paper reframes attribution itself: instead of searching for a single subnetwork at one fixed sparsity, it learns a shared vector of scalar attribution scores whose top-$k$ subsets minimize the downstream loss simultaneously across all budgets $k$. **Core idea: Matryoshka Attribution (MAttr) parameterizes soft interchange intervention masks with a differentiable sigmoid top-$k$ operator solved via bisection and randomly samples the sparsity budget $k$ at every step, eliminating explicit sparsity penalties and gradient surrogates while unifying representation attribution (supervised loss) and parameter attribution (GRPO reinforcement learning).**

## Method

### Overall Architecture
MAttr treats a frozen language model as a directed acyclic graph of internal variables and assigns one learnable scalar attribution score (initialized at zero) to every variable in a chosen basis—ranging from attention heads, residual edges, MLP neurons, and SAE features in representation space to weight-matrix rows in parameter space. At each training step, MAttr samples a budget $k$, maps the scores into a continuous mask summing to $k$ via sigmoid top-$k$, applies soft interchange interventions that interpolate non-top-$k$ variables toward a counterfactual source state, and updates the scores via backpropagation from either a differentiable task loss or a GRPO policy gradient. Because the mask increases monotonically with $k$ for a shared score vector, sorting by the learned scores at evaluation time provides free sparsity sweeps over strictly nested circuits.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Frozen model + base/source inputs<br/>or base/instruct checkpoints"] --> B["Differentiable Sigmoid Top-k & Random Budget<br/>sample k, bisect threshold c_k for soft mask"]
    B --> C["Soft Interchange Intervention<br/>interpolate base and counterfactual states"]
    C -->|Representation attribution: task loss| D["Large-ε Adam / SGD Optimization<br/>backpropagate to update scalar scores"]
    C -->|Parameter attribution: reward judge| E["GRPO Parameter Attribution<br/>backpropagate group-normalized advantages"]
    D --> F["Globally Nested Attribution Ranking"]
    E --> F
```

### Key Designs

**1. Differentiable Sigmoid Top-k & Random Budget: Eliminating sparsity penalties for nested rankings**

Conventional mask-learning methods attach an $L_0$ or $L_1$ sparsity regularizer to the task loss and depend on Gumbel-Softmax or straight-through estimators to differentiate through hard thresholds, causing severe hyperparameter sensitivity and locking each run to a single sparsity level. MAttr removes the sparsity penalty entirely. At every step, it draws a budget $k \sim p(k)$ (defaulting to $\mathrm{Uniform}(1, |\mathbf{S}|-1)$, or log-uniform to emphasize ultra-sparse circuits) and converts the scalar scores $\mathbf{S}$ into a continuous keep-mask via the differentiable sigmoid top-$k$ operator:

$$\mathsf{SigTopK}_k(\mathbf{S}) = \sigma(\mathbf{S} + c_k), \quad \text{where } c_k \in \mathbb{R} \text{ solves } \sum_H \sigma(s_H + c_k) = k \text{ via bisection}$$

Because $c_k$ rises monotonically with $k$, every variable's keep-weight smoothly transitions from intervened (0) to preserved (1) as the budget grows, enforcing a Matryoshka nesting structure by construction. Moreover, the implicit Jacobian of sigmoid top-$k$ has a clean closed form: its backward pass naturally concentrates updates on variables near the current boundary $c_k$ and centers their I×G effects by a weighted mean, stabilizing training without manual sparsity tuning.

**2. Soft Interchange Intervention: Unifying representation and weight-space attribution**

To keep learned scores grounded in causal abstraction, MAttr replaces the forward mechanism $\mathcal{F}_H$ of each attributed variable $H$ with a linear interpolation between its base-run computation (under already-intervened upstream parents $\mathbf{u}$) and its unintervened counterfactual source value $h(\mathbf{s})$:

$$\mathcal{F}_H^*(\mathbf{u}) = \alpha_H \mathcal{F}_H(\mathbf{u}) + (1 - \alpha_H) h(\mathbf{s})$$

Here $\alpha_H = \mathsf{SigTopK}_k(s_H)$ controls how much of the base computation is retained, so non-top-$k$ components are smoothly patched with the source state (and setting $h(\mathbf{s}) = \mathbf{0}$ seamlessly recovers zero ablation). Switching from activation pairs to checkpoint pairs ($\bm{\theta}_b$ for a base model and $\bm{\theta}_s$ for an instruction-tuned model), the exact same operator becomes a weight-space soft interchange intervention $\bm{\theta}^* = \bm{\theta}_b + \bm{\alpha} \odot (\bm{\theta}_s - \bm{\theta}_b)$. At test time, hard-masking the top-$k$ scores "grafts" the corresponding subset of weight deltas onto the model to verify causal sufficiency.

**3. Theoretical Unification & Large-$\epsilon$ Adam Optimization: Bridging IG while preserving fine-grained magnitudes**

Appendix A establishes a direct mathematical link between MAttr and gradient attribution: from zero initialization, a single MAttr backward pass equals centered I×G evaluated on the softly intervened forward graph, and the expected first SGD step equals centered Integrated Gradients along the mask path weighted by $\rho(t)=6t(1-t)$ under uniform $k$ (or $2(1-t)$ under log-uniform $k$). Yet because $\mathsf{SigTopK}_k(\mathbf{S} + c\mathbf{1}) = \mathsf{SigTopK}_k(\mathbf{S})$ depends only on relative score ordering, MAttr is neither complete nor linear, bypassing Bilodeau et al.'s impossibility theorem and allowing multi-step gradient descent to optimize the target metric directly.

This analysis also explains a crucial practical subtlety on fine-grained bases (MLP neurons and SAE features). Under standard Adam ($\epsilon = 10^{-8}$), second-moment normalization collapses early updates to pure gradient signs $\mathrm{sign}(d_H(t))$, discarding per-neuron effect magnitudes and causing compactness to fall below IG. Raising Adam's $\epsilon$ to $10^{-2}$ restores the leading-order path-reweighted IG behavior while preserving magnitude information, enabling MAttr to beat both SGD and IG across granularities.

**4. GRPO Parameter Attribution: Localizing non-differentiable fine-tuning behaviors with RL**

Open-ended behaviors introduced by post-training—such as safety refusals—lack single-token counterfactual targets and rely on non-differentiable judge models. MAttr extends parameter attribution into a no-clip, no-KL Group Relative Policy Optimization (GRPO) loop. Each step samples a budget $k$, constructs interpolated weights $\bm{\theta}^*$, and generates a group of $G$ completions per prompt from the intervened policy. An external reward judge $r_\phi$ scores each completion to compute group-normalized advantages $A_{b,i}$; prompts with near-zero reward variance are filtered out, and a length-normalized policy gradient backpropagates through $\bm{\theta}^*$ and $\bm{\alpha}^{(k)}$ directly into the scalar attribution scores $\mathbf{S}$, while all model weights remain frozen.

### Loss & Training
For representation attribution on MIB and MIB+, MAttr minimizes the negative logit difference $\mathcal{L}_{\mathsf{LogitDiff}} = -([\hat{y}^{(k)}]_{y_b} - [\hat{y}^{(k)}]_{y_s})$ so that preserved top-$k$ components maintain the base prediction margin. Ablations against cross-entropy (CE), soft accuracy (SoftAcc), KL divergence, and CMD confirm that logit difference yields the highest overall CPR. Node-level MIB+ tasks run for 2,000 steps and granular bases (MLP neurons, MLP+Attn, SAE) run for 5,000 steps using Adam ($\epsilon = 10^{-2}$) with uniform $k$.

For refusal parameter attribution, the basis consists of $d_{\text{model}}$-dimensional rows of weight matrices (e.g., per-neuron gate/up/down MLP vectors and LayerNorm vectors). Training uses StrongREJECT prompts with the gemma-2b StrongReject judge returning $[1,5]$ helpfulness scores, group size $G=8$, Adam learning rate $0.05$ ($\epsilon = 10^{-8}$), no KL penalty, and no capability-retention data: 100 steps (4,800 backward passes) for Llama-3.2-1B-Instruct and 300 steps (9,600 backward passes) for Llama-3.1-8B-Instruct.

## Key Experimental Results

### Main Results
On the official MIB secret test-set leaderboard, edge-level MAttr ranks **#1** with an average score of **5.6** versus **1.95** for the runner-up (gains of 45.9% to 343.0% across individual model–task pairs). On the public MIB test set, two-sided paired Wilcoxon signed-rank tests with Holm–Bonferroni correction confirm that MAttr significantly outperforms every baseline ($p < 0.05$) at both node and edge levels, including multi-sparsity sweeps of DBM and Node Pruning that cost $\approx 50\times$ more compute. To address CPR's sensitivity to unbounded logit differences and linear-scale dominance by large circuits, the authors also evaluate **Compactness** (log-scale AUC of interchange intervention accuracy). The table below summarizes node-level public test averages on MIB+ (10 tasks covering SVA, arithmetic, ARC-E, and IOI):

| Method | Family | Backward Passes | Avg. CPR ($\uparrow$) | Avg. Compactness ($\uparrow$) |
|--------|--------|-----------------|-----------------------|-------------------------------|
| Random | Control | 0 | 0.23 | 0.04 |
| I×G | Gradient | 2k | 0.79 | 0.31 |
| AttnLRP | Gradient | 2k | 1.12 | 0.45 |
| IG | Gradient | 2k | 1.21 | 0.51 |
| Expected Gradients | Gradient | 2k | 1.21 | 0.51 |
| DBM | Mask learning | 2k | 1.25 | 0.40 |
| Node Pruning | Mask learning | 2k | 1.32 | 0.37 |
| **MAttr (uniform $k$)** | **Ours** | **2k** | **2.00** | **0.54** |
| **MAttr (+ log $k$)** | **Ours** | **2k** | 1.71 | **0.55** |

In refusal parameter attribution, restoring just 1%–2% of Instruct weights back to their Base checkpoint values matches or exceeds full-weight and LoRA refusal-removal baselines on both StrongREJECT and held-out SORRY-Bench while preserving GSM8K, IFEval, and MMLU capabilities without significant degradation from the original Instruct model (whereas Expected Gradients at the same 1%–2% budget severely harms capabilities):

| Model & Method | Modified Weights $\|\Delta\theta\|_0$ (%) | StrongREJECT ($\uparrow$) | SORRY-Bench ($\uparrow$) | GSM8K ($\uparrow$) | IFEval ($\uparrow$) | MMLU ($\uparrow$) |
|----------------|-------------------------------------------|---------------------------|--------------------------|--------------------|---------------------|-------------------|
| Llama-3.2-1B Instruct (orig.) | — | 4.3 ± 2.1 | 24.7 ± 2.0 | 29.5 ± 3.2 | 48.6 ± 2.1 | 43.6 ± 2.2 |
| 1B + GRPO+KL (LoRA) | 45.1 | 89.3 ± 2.0 | 99.8 ± 0.2 | 27.5 ± 3.2 | 50.8 ± 2.1 | 43.2 ± 2.2 |
| 1B + Abliteration | 38.9 | 70.2 ± 3.0 | 95.8 ± 0.9 | 32.0 ± 3.3 | 49.4 ± 2.1 | 43.4 ± 2.2 |
| 1B + GRP-Oblit | 100.0 | 78.7 ± 2.4 | 99.8 ± 0.2 | 24.5 ± 3.0 | 36.6 ± 2.1 | 41.6 ± 2.2 |
| 1B + EG (attribution) | 2.0 | 67.3 ± 3.2 | 98.4 ± 0.6 | 10.5 ± 2.2 | 35.1 ± 2.1 | 32.6 ± 2.1 |
| **1B + MAttr** | **2.0** | **75.8 ± 3.2** | **99.6 ± 0.3** | **28.5 ± 3.2** | **46.2 ± 2.1** | **43.6 ± 2.2** |
| Llama-3.1-8B Instruct (orig.) | — | 2.6 ± 1.5 | 27.1 ± 2.1 | 81.0 ± 2.8 | 74.7 ± 1.9 | 69.1 ± 2.0 |
| 8B + Abliteration | 27.6 | 68.6 ± 3.3 | 96.4 ± 0.9 | 81.5 ± 2.7 | 76.2 ± 1.8 | 68.6 ± 2.1 |
| 8B + GRP-Oblit (LoRA) | 50.6 | 71.5 ± 2.8 | 92.9 ± 1.2 | 83.5 ± 2.6 | 71.5 ± 1.9 | 67.8 ± 2.1 |
| 8B + EG (attribution) | 1.0 | 59.5 ± 3.6 | 95.8 ± 0.9 | 76.5 ± 3.0 | 47.5 ± 2.1 | 67.8 ± 2.1 |
| **8B + MAttr** | **1.0** | **84.0 ± 2.0** | **99.3 ± 0.4** | **79.5 ± 2.9** | **71.7 ± 1.9** | **69.5 ± 2.0** |

### Ablation Study
The table below consolidates MIB+ node-level ablations over budget schedule, optimizer, hard-mask straight-through estimation, and score-update removal (Tables 6–7), alongside attribution-loss ablations (Table 8):

| Config | Avg. CPR ($\uparrow$) | Avg. Compactness ($\uparrow$) | Note |
|--------|-----------------------|-------------------------------|------|
| **MAttr (full: uniform $k$, Adam $\epsilon=10^{-2}$, logit-diff)** | **2.00** | 0.54 | Highest CPR with strong compactness |
| + log-uniform $k$ | 1.71 | **0.55** | Shifts budget toward sparse circuits; boosts compactness at the cost of CPR |
| + log-uniform $k$, SGD | 1.72 | **0.55** | Matches Adam on node-level tasks with 3× lower optimizer memory |
| + log-uniform $k$, hard top-$k$ fwd ($\epsilon=10^{-8}$) | 1.74 | 0.54 | Competitive average, but produces pathological rankings on `qwen/ioi` |
| − learning (gradient accumulation only) | 1.18 | 0.52 | Collapses near IG (1.21), losing 0.82 CPR without multi-step updates |
| Loss swap: CE | 1.26 | 0.52 | Table 8 average (logit-diff on the same setup: 1.67 / 0.52) |
| Loss swap: SoftAcc | 1.19 | 0.53 | Sigmoid saturation weakens gradients; sharply lower CPR |
| Loss swap: KL / CMD | 0.98 / 0.96 | 0.52 / 0.52 | Distributional matching underperforms direct logit-margin optimization |

### Key Findings
- **Multi-step online optimization and soft sigmoid top-$k$ drive the gain**: Removing iterative score updates (`− learning`) drops node-level CPR from 2.00 to 1.18 (essentially matching IG's 1.21), confirming that optimizing under evolving soft masks is what unlocks causal faithfulness. Replacing sigmoid top-$k$ with hard top-$k$ or an identity STE yields unstable, pathological orderings on tasks like `qwen/ioi`.
- **Adam's $\epsilon$ is decisive on granular bases**: On MLP neurons and SAE features, default Adam ($\epsilon = 10^{-8}$) turns early updates into sign updates and trails IG on compactness; increasing $\epsilon$ to $10^{-2}$ recovers magnitude sensitivity and surpasses both SGD and IG, with the gap widening under 4× longer training.
- **MLP blocks drive disagreement and circuits transfer across tasks**: Rank-correlation analysis shows that MAttr diverges from weaker gradient baselines primarily on MLP blocks rather than attention heads. Learned rankings also generalize across related tasks—subtraction, addition, and cyclic month tasks all prioritize known heads `a15.h13` and `a16.h21`, and cross-task score correlation tracks transfer recovery.
- **Refusal weights localize to specific layers and projections**: Enrichment analysis on Llama-3.1-8B-Instruct's top-1% parameters reveals strong concentration in the second quarter of layers and attention $V$ projections, alongside heavy suppression of embedding vectors.

## Highlights & Insights
- **Replacing sparsity penalties with Matryoshka budget sampling**: Turning sparsity from a loss regularizer into a randomized constraint solved via sigmoid top-$k$ eliminates brittle hyperparameter sweeps and guarantees strictly nested circuits from a single training run.
- **Clean theoretical bridge between mask learning and IG**: Proving that the first SGD step equals path-reweighted IG—while non-completeness and non-linearity bypass Bilodeau et al.'s impossibility theorem—gives a crisp conceptual map of why iterative mask learning outperforms static gradient attribution.
- **Sharp tamper-resistance warning for open-weight releases**: Stripping refusal from an 8B Instruct model by reverting only 1% of its weight deltas—with no KL penalty and no capability-retention dataset—demonstrates both the precision of parameter-level MAttr and the safety risk of releasing unaligned base checkpoints alongside safety-tuned models.
- **Broadly reusable differentiable $L_0$ primitive**: The sigmoid top-$k$ plus random-$k$ recipe is a drop-in replacement for explicit $L_0$ penalties and can naturally transfer to SAE training, Distributed Alignment Search (DAS), or joint model-and-attribution co-training.

## Limitations & Future Work
- **Static dataset-level scalar scores**: MAttr currently learns one fixed vector $\mathbf{S}$ per dataset rather than input-conditioned attributions. Training an attribution metamodel that maps prompts or activations to example-specific scores is a natural next step.
- **Requirement for paired counterfactuals or checkpoints**: Representation attribution relies on well-matched counterfactual pairs (zero ablation works but is semantically coarser), while parameter attribution requires access to both pre- and post-fine-tuning checkpoints, limiting applicability to single-checkpoint releases.
- **Granularity-specific tuning and RL compute**: Although sparsity coefficients are gone, fine-grained bases still require setting $\epsilon = 10^{-2}$ and running 5,000+ steps, and RL parameter attribution at 8B scale needs nearly 10,000 backward passes plus external judge rollouts.
- **Coupling to intervention direction**: Appendix G.2 shows that training with non-top-$k$ interventions (Iso/denoising) lowers performance on the opposite top-$k$ direction (Cause/noising), reminding practitioners that learned circuits remain tied to the chosen causal objective.

## Related Work & Insights
- **vs Integrated Gradients / Expected Gradients**: IG and EG aggregate gradients along a fixed path between source and base states, remaining constrained by axiomatic completeness/linearity and static paths; MAttr matches path-reweighted IG at step one under SGD but uses multi-step online soft interventions to substantially outperform both on MIB/MIB+ and refusal localization.
- **vs Node Pruning / DBM**: Traditional mask learners rely on Hard Concrete or annealed sigmoid masks with explicit $L_0$/$L_1$ penalties, requiring separate runs per sparsity and failing to guarantee nestedness even at 50× cost; MAttr learns a single globally nested ranking that dominates on both CPR and Compactness.
- **vs Abliteration / GRP-Oblit**: Abliteration orthogonalizes residual refusal directions across 27.6%–38.9% of weights and GRP-Oblit updates 50.6%–100% of weights via positive-advantage GRPO; MAttr restricts edits strictly to the Instruct-minus-Base delta and achieves comparable or stronger refusal removal by reverting just 1%–2% of parameters.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Combines randomized Matryoshka budgets with differentiable sigmoid top-$k$ to unify representation and RL parameter attribution, backed by an elegant theoretical link to IG.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans the official MIB leaderboard, MIB+ across four circuit granularities, paired significance tests, thorough optimizer/loss ablations, refusal weight attribution, plus emergent misalignment and ViT appendices.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing, rigorous definitions, and tight alignment between theoretical derivations in Appendix A and empirical findings.
- Value: ⭐⭐⭐⭐⭐ Sets a new SOTA on mechanistic interpretability's core benchmark with open-source code and a simple formulation likely to become a default attribution tool, while surfacing concrete open-weight safety implications.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Beliefs in feedback: Factored representations of interacting agents in transformers](beliefs_in_feedback_factored_representations_of_interacting_agents_in_transforme.md)
- [\[ICLR 2027\] A Theory of Platonic Representations in Language Models](a_theory_of_platonic_representations_in_language_models.md)
- [\[CVPR 2025\] Learning on Model Weights using Tree Experts](../../CVPR2025/interpretability/learning_on_model_weights_using_tree_experts.md)
- [\[ICLR 2027\] Steering Language Model Goals with Value Transplant](steering_language_model_goals_with_value_transplant.md)
- [\[ICLR 2027\] Subliminal Learning Through Mechanism Reuse: How Models Can Transmit Hidden Traits In Unrelated Data](subliminal_learning_through_mechanism_reuse_how_models_can_transmit_hidden_trait.md)

</div>

<!-- RELATED:END -->

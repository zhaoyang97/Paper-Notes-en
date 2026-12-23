---
title: >-
  [Paper Note] Rethinking Language Model Scaling under Transferable Hypersphere Optimization
description: >-
  [NeurIPS 2026][LLM (Other)][Hypersphere Optimization] HyperP establishes hyperparameter transfer laws across width, depth, data tokens, and MoE granularity on Frobenius hyperspheres, achieving 1.58x compute efficiency leverage and non-increasing instability metrics.
tags:
  - NeurIPS 2026
  - LLM (Other)
  - Hypersphere Optimization
  - Scaling Laws
  - Mixture of Experts
date: 2026-10-30
content_hash: b8d4a6e12f0c975a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/rethinking_language_model_scaling_under_transferable_hypersphere_optimization/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/rethinking_language_model_scaling_under_transferable_hypersphere_optimization/) for clean math rendering, diagrams, and cross-venue search.

# Rethinking Language Model Scaling under Transferable Hypersphere Optimization

**Conference**: NeurIPS 2026  
**arXiv**: [2603.28743](https://arxiv.org/abs/2603.28743)  
**OpenReview**: [https://openreview.net/forum?id=Yiph6nL9MR](https://openreview.net/forum?id=Yiph6nL9MR)  
**Code**: [https://github.com/microsoft/ArchScale](https://github.com/microsoft/ArchScale)  
**Area**: LLM (Other)  
**Keywords**: hypersphere optimization, learning rate transfer laws, Muon optimizer, mixture of experts, training stability  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/rethinking_language_model_scaling_under_transferable_hypersphere_optimization/](https://en.papernotes.org/NeurIPS2026/llm_nlp/rethinking_language_model_scaling_under_transferable_hypersphere_optimization/)  

## TL;DR
Addressing the absence of hyperparameter transfer laws and training instability under second-order matrix optimizers, this paper proposes HyperP (Hypersphere Parameterization) and SqrtGate on Frobenius hyperspheres, achieving zero-shot optimal learning rate transfer across model width, depth, token budgets, and MoE granularity while delivering 1.58x compute efficiency leverage at $6\times 10^{21}$ FLOPs with non-increasing instability metrics.

## Background & Motivation
Neural scaling laws serve as the foundational pillar for compute-optimal pretraining of large language models. In standard practice, architectural exploration, data curricula, and hyperparameter recipes are tuned on small-scale proxy models with the expectation that observed optimal configurations generalize directly to massive compute budgets. However, identifying true scaling behaviors requires every model along the compute trajectory to operate under near-optimal hyperparameters for its own scale. Under conventional first-order optimization such as AdamW, existing frameworks like $\mu$P and $\mu$P++ derive learning rate transfer across model width and depth, yet they largely overlook how optimal learning rates scale with training token horizons under second-order or matrix-preconditioned optimizers, and they provide no structural guarantees against scaling instabilities such as logit explosion, activation outliers, and loss spikes.

To keep large runs from diverging, practitioners routinely apply ad-hoc heuristics, including z-loss penalties and intricate weight decay schedules. Nevertheless, these patches are fragile: the optimal weight decay interacts non-trivially with the learning rate, training horizon, and hidden width, severely complicating hyperparameter transferability across scales. Recent advances in hypersphere optimization constrain weight matrices to fixed-norm spheres, offering natural structural bounds on linear projection outputs. Yet existing variants such as MuonH suffer from critical shortcomings: they mistakenly assume that hypersphere normalization inherently grants depth transferability—neglecting accumulated angular drift across deep residual branches—and they lack principled scaling laws across training token budgets and Mixture-of-Experts (MoE) routing granularities.

Overcoming these barriers requires a rigorous scaling theory specifically tailored to the Riemannian geometry of hypersphere optimization. **Core idea: this paper introduces HyperP (Hypersphere Parameterization) for Frobenius-sphere optimization with Muon, proving that weight decay is a first-order no-op under manifold projection, establishing that Depth-$\mu$P remains mathematically indispensable, discovering a universal data-scaling exponent of 0.32 shared with AdamW, and proposing SqrtGate to maintain RMS invariance across MoE granularities, collectively enabling end-to-end optimal learning rate transfer and transferable training stability.**

## Method

### Overall Architecture
HyperP aims to eliminate multidimensional hyperparameter grid searches across scaling runs by allowing a single base learning rate tuned at the smallest scale (e.g., 208M active parameters on 10.4B tokens) to transfer optimally to frontier compute budgets. Built on the MuonH optimizer constrained to the Frobenius hypersphere, the framework projects updates onto the manifold tangent space to eliminate weight decay, scales learning rates with depth to prevent residual function perturbation accumulation, incorporates an empirical power-law learning rate decay across token budgets, and equips MoE layers with SqrtGate to stabilize router signal norms.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input token streams & base learning rate tuned at proxy scale"] --> B["Frobenius hypersphere optimization & weight decay elimination<br/>Tangent-space projection renders weight decay a first-order no-op"]
    B --> C["Geometric width & depth transfer laws<br/>Isotropic RMS preservation for width + Depth-μP for residual drift"]
    C --> D["Data-scaling power-law schedule<br/>Universal magic exponent 0.32 decay across token horizons"]
    D --> E["SqrtGate granularity-invariant MoE routing<br/>Square-root gating removes fine-grained output RMS collapse & logit spikes"]
    E --> F["Transferable optimal pretraining & bounded stability indicators"]
```

### Key Designs

**1. Frobenius-sphere projection & weight decay elimination: collapsing 2D grid searches to 1D**

Standard optimizers require sweeping learning rate $\eta$ and weight decay $\lambda$ jointly, where the optimal $\lambda$ shifts intricately with model geometry and duration. This paper proves that under Frobenius-sphere optimization, weight decay is fundamentally redundant. Let $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ satisfy $\|W\|_F = c_W$, define the raw update $\widetilde{W} = W + \Delta$, and project back via $W^+ = c_W \frac{\widetilde{W}}{\|\widetilde{W}\|_F}$. For small $\|\Delta\|_F$, first-order Taylor expansion reveals that only the tangent component survives:
$$W^+ - W = \Pi_T(\Delta) + \mathcal{O}(\|\Delta\|_F^2), \quad \Pi_T(\Delta) = \Delta - \frac{\langle \Delta, W \rangle_F}{\|W\|_F^2} W$$
When standard decoupled weight decay is included, $\Delta = -\eta G - \eta \lambda W$. Because the radial vector $W$ is annihilated by the tangent projection operator $\Pi_T(W) = W - \frac{\langle W, W \rangle_F}{\|W\|_F^2} W = 0$, the weight decay term exerts zero first-order influence on the actual parameter update:
$$W^+ - W = -\eta \Pi_T(G) + \mathcal{O}(\eta^2)$$
Setting $\lambda = 0$ in MuonH incurs zero performance penalty while shrinking the hyperparameter search space from a joint 2D plane to a single 1D scalar $\eta$.

**2. Width and depth manifold transfer laws: disproving MuonH depth invariance**

For width scaling, using the spectral-Frobenius norm inequality $\|W\|_2 \le \|W\|_F \le \sqrt{r} \|W\|_2$ with $r = \text{rank}(W)$, the orthogonalizing dynamics of Muon encourage a flat singular-value spectrum. Enforcing $\|W\|_F = C \sqrt{d_{\text{out}}}$ guarantees that for typical inputs $X$, $\|WX\|_2 \approx \frac{\|W\|_F}{\sqrt{\min(d_{\text{in}}, d_{\text{out}})}} \|X\|_2$, which directly yields $\|WX\|_{\text{rms}} \approx C \|X\|_{\text{rms}}$, preserving width transfer without requiring an explicit $1/w$ learning rate multiplier as in standard $\mu$P.

For depth scaling, previous literature claimed that MuonH was inherently transferable across depths due to fixed weight norms. This paper refutes this claim via rigorous perturbation analysis. In an $L$-layer residual network $x_{l+1} = x_l + \alpha_L f_l(x_l; W_l)$, when both weights and updates are normalized to fixed Frobenius norms ($\|U_l\|_F = c_G$), each layer introduces a linearized perturbation $\|b_l\|_F = \mathcal{O}(\alpha_L \eta_l)$. Summing across $L$ layers yields a cumulative function-space perturbation:
$$\|\Delta x_L\|_F = \mathcal{O}(L \alpha_L \eta_l)$$
To maintain an $\mathcal{O}(1)$ function perturbation as depth grows under standard residual scaling $\alpha_L = L^{-1/2}$, the learning rate must scale as:
$$\eta_l = \mathcal{O}\left(\frac{1}{L \alpha_L}\right) = \mathcal{O}(L^{-1/2})$$
This theoretical necessity holds for both Pre-Norm and Post-Norm blocks. Without Depth-$\mu$P, the empirical optimal learning rate drops sharply from 0.016 at $d=8$ to 0.008 at $d=24$; incorporating $\eta \propto 1/\sqrt{d}$ successfully anchors the optimal learning rate across all depths.

**3. Token-scaling power-law transfer: universal magic exponent 0.32**

Bridging the theoretical gap in how learning rates scale with training token volume $T$, the authors vary data budgets from 10.4B to 166.4B tokens on a fixed architecture and fit parabolic curves in log-learning rate space. The optimal learning rate adheres to a tight power law:
$$\eta^* = 24.27 \cdot T^{-0.320}$$
Leave-one-out cross-validation yields a mean absolute prediction error of merely 1.50%. Remarkably, this exponent of 0.32 matches the exact empirical exponent reported for AdamW across distinct architectures and datasets, indicating that $T^{-0.32}$ is likely a universal characteristic of gradient-based optimization on neural data manifolds, agnostic to whether the optimizer is first-order or second-order. HyperP consequently sets the hidden weight learning rate multiplier to $\propto 1 / (T^{0.32} \sqrt{d})$.

**4. SqrtGate granularity-invariant MoE routing: eliminating output signal collapse**

In Mixture-of-Experts with Top-$k$ routing, standard softmax gating forms outputs via $y_{\text{route}} = \sum_{i=1}^k g_i E_i(x)$ with $\sum g_i = 1$. Under hypersphere optimization, expert output norms are equalized ($\|E_i(x)\|_{\text{rms}} = r$) and inter-expert correlation is weak. Consequently, the routing output norm behaves as $\|y_{\text{route}}\|_{\text{rms}} \approx r \sqrt{\sum_{i=1}^k g_i^2}$. When tokens are distributed across experts ($g_i \approx 1/k$), the routed output shrinks as:
$$\|y_{\text{route}}\|_{\text{rms}} \approx \frac{r}{\sqrt{k}}$$
This granularity-induced signal attenuation destabilizes representations and triggers router logit explosion. SqrtGate remedies this by replacing routing weights with their square roots:
$$y_{\text{route}}' = \sum_{i=1}^k \sqrt{g_i} E_i(x), \quad \sum_{i=1}^k g_i = 1$$
This formulation ensures that the output RMS remains mathematically invariant to expert granularity $k$:
$$\|y_{\text{route}}'\|_{\text{rms}} \approx r \sqrt{\sum_{i=1}^k (\sqrt{g_i})^2} = r \sqrt{\sum_{i=1}^k g_i} = r$$
SqrtGate stabilizes signal propagation, reducing router logit z-value peaks by $5\times$ (from $>190$ to $<40$) and preventing training breakdown under fine-grained expert scaling.

### Loss & Training
1. **HyperP Parameterization**: Matrix-like hidden weights use MuonH with learning rate multiplier $1 / (T^{0.32} \sqrt{d})$, initialization standard deviation $1/\sqrt{d_{\text{in}}}$, residual branch multiplier $1/\sqrt{2d}$, and weight decay set to 0. Unembedding weights use AdamH with multiplier $1/\sqrt{d}$, while vector parameters and embeddings use AdamW with multiplier $1/\sqrt{d}$ and zero weight decay.
2. **MoE Auxiliary Load Balancing**: Uses the global-batch Switch balance loss $\mathcal{L}_{\text{aux}} = \gamma \cdot N \cdot \sum_{i=1}^N f_i \cdot P_i$. Because hypersphere constraints inherently bound projection logits ($\|Wx\|_{\text{rms}} \le C \sqrt{d_{\text{in}} / d_{\text{out}}} \|x\|_{\text{rms}}$), the auxiliary penalty does not compete destructively with language modeling. The loss weight is set aggressively to $\gamma = 0.1$ (compared to typical $10^{-2}$ or auxiliary-free methods), yielding optimal perplexity while reducing expert load imbalance (Mean MaxVio) to 0.086.
3. **Training Protocol**: Models train on SlimPajama with 4K context length and 2M token batch sizes (below critical batch size), following a linear decay to 10% peak learning rate without warmup.

## Key Experimental Results

### Main Results
Evaluated on SlimPajama using exact Chinchilla FLOPs, HyperP is compared against a well-tuned Muon baseline (with $\mu$P++ and $1/w$ weight decay scaling), uncalibrated MuonH, and MoE architectures. Compute Efficiency Leverage (CEL) measures $\rho = C_{\text{base}} / C^*$, where values $>1$ signify higher compute efficiency than the Muon baseline.

| Depth $d$ | Training FLOPs | Muon Baseline (nats) | Vanilla MuonH (nats) | MuonH+HyperP (nats) | HyperP CEL |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 8 | $2.14 \times 10^{19}$ | 2.4777 | 2.4845 | 2.4804 | $0.99\times$ |
| 12 | $1.49 \times 10^{20}$ | 2.2257 | 2.2099 | 2.2192 | $1.04\times$ |
| 16 | $6.59 \times 10^{20}$ | 2.0671 | 2.0500 | 2.0526 | $1.16\times$ |
| 20 | $2.19 \times 10^{21}$ | 1.9591 | 1.9558 | 1.9311 | $1.35\times$ |
| 24 | $5.96 \times 10^{21}$ | 1.8785 | 1.9015 | **1.8365** | **$1.58\times$** |

At the largest compute budget ($5.96 \times 10^{21}$ FLOPs), MuonH+HyperP delivers $1.58\times$ CEL over the Muon baseline, with the efficiency margin widening monotonically as scale increases. In contrast, vanilla MuonH deteriorates to $0.70\times$ CEL at depth 24 due to depth-transfer mismatch. Furthermore, the MoE variant ($S=8, k=8$) achieves up to $3.38\times$ CEL over dense baselines under transferred hyperparameters.

### Ablation Study
Ablation experiments isolate the necessity of Depth-$\mu$P, the safety of eliminating weight decay, and the role of SqrtGate across MoE granularities.

| Configuration / Ablation | Scope / Setting | Primary Metric / Optimal $\eta^*$ | Key Observation |
| :--- | :--- | :--- | :--- |
| Muon (tuned $\lambda=10^{-3}$) | Optimizer comparison ($d=8$) | Best Val Loss: 2.479 ($\eta^*=0.0222$) | Highly sensitive to $\lambda$; sub-optimal $\lambda$ degrades loss by +0.021 nats |
| MuonH ($\lambda=0$, HyperP) | Weight decay removal ($d=8$) | Best Val Loss: **2.475** ($\eta^*=0.0155$) | Eliminating weight decay matches or slightly outperforms tuned Muon |
| Without Depth-$\mu$P | Depth scaling ($d=8 \to 24$) | $\eta^*: 0.016 \to 0.008$ | Optimal learning rate drops by 50%; loss curvature sharpens dramatically |
| With Depth-$\mu$P | Depth scaling ($d=8 \to 24$) | $\eta^*: 0.014 \sim 0.016$ | Optimal learning rate remains stationary across all model depths |
| Standard Gating ($k=64$) | MoE granularity scaling | Best Val Loss: 2.3244 | Gains saturate past $k=16$; routed signal shrinks as $1/\sqrt{k}$ |
| SqrtGate ($k=64$) | MoE granularity scaling | Best Val Loss: **2.3154** | Outperforms baseline at all $k$, extending optimal scaling to $k=32$ |
| Auxiliary Loss $\gamma=10^{-3}$ | MoE load balance weight | Loss: 2.334, MaxVio: 0.848 | Severe expert load imbalance across ranks |
| Auxiliary Loss $\gamma=10^{-1}$ | MoE load balance weight | Loss: **2.332**, MaxVio: **0.086** | Near-uniform expert routing achieved without hurting validation loss |

### Key Findings
- **Compounding gains at frontier compute**: Tuning a single base learning rate at 208M parameters yields efficiency advantages that grow monotonically with scale (from $0.99\times$ at $d=8$ to $1.58\times$ at $d=24$), proving that small-scale tuning errors compound catastrophically if transfer laws are inaccurate.
- **Transferable stability without tuning**: All six monitored instability metrics (attention/router z-values, output RMS, outlier percentages) remain bounded and non-increasing as parameter count scales from 913M to 13.3B, reversing the usual trend where larger models exhibit severe activation outliers.
- **Extreme robustness of optimal loss fitting**: Because validation loss is a second-order quantity in log-learning rate space, 5 sweep points suffice to achieve $<0.04\%$ loss prediction error ($\sim 0.001$ nats), drastically reducing proxy search compute.

## Highlights & Insights
- **Geometric elimination of weight decay**: Proving that weight decay projects to zero in the tangent space of the Frobenius sphere elegantly removes an entire optimization dimension, eliminating the treacherous co-tuning of $\lambda$ with learning rate and duration.
- **Universal data-scaling exponent**: Identifying that the $T^{-0.32}$ power law holds identically across AdamW and second-order Frobenius-sphere Muon points to an intrinsic, optimizer-agnostic geometric scaling property of neural network loss landscapes.
- **Principled SqrtGate derivation**: Rather than tuning ad-hoc scaling constants for fine-grained routing, SqrtGate derives square-root weighting from basic vector summation norms under weak correlation, naturally safeguarding energy conservation across expert granularities.

## Limitations & Future Work
- **Reliance on canonical Chinchilla ratios**: The compute trajectory assumes standard Chinchilla token-to-parameter ratios, which may diverge under specialized domain mixtures or synthetic pretraining datasets.
- **Empirical nature of data-scaling exponent**: While the 0.32 exponent is empirically verified across multiple optimizers, an analytical theoretical proof grounded in data manifold intrinsic dimension remains open.
- **Architectural generalization**: Experimental validations focus on modern Transformer and MoE variants; validating HyperP on linear attention, state space models (SSMs), or recurrent hybrids remains future work.

## Related Work & Insights
- **vs Standard $\mu$P / $\mu$P++**: While $\mu$P formalizes width and depth scaling for AdamW, it ignores token horizon scaling and does not prevent large-scale numerical explosions; HyperP tailors transfer to Frobenius-sphere Muon, discards weight decay, and integrates token scaling with structural stability.
- **vs Vanilla MuonH**: Vanilla MuonH presumed that sphere normalization automatically conferred depth transferability; HyperP formally proves and empirically demonstrates that cumulative residual drift requires explicit Depth-$\mu$P scaling.
- **vs Auxiliary-Loss-Free MoE**: Recent MoE architectures discard auxiliary load-balancing losses to prevent language modeling degradation; HyperP demonstrates that bounded logits under hypersphere constraints permit large auxiliary weights ($\gamma=0.1$), achieving both optimal perplexity and expert balance.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first end-to-end transfer framework for hypersphere optimization, disproves MuonH depth invariance, and introduces SqrtGate.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 208M to 13.3B parameters, tracks 6 numerical stability indicators, and validates across width, depth, data, and MoE dimensions.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical proofs, coherent narrative progression, and comprehensive empirical figures and tables.
- Value: ⭐⭐⭐⭐⭐ Provides an immediately applicable, highly robust hyperparameter transfer and stability framework for frontier LLM pretraining with Muon.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Sparse Layers are Critical to Scaling Looped Language Models](sparse_layers_are_critical_to_scaling_looped_language_models.md)
- [\[NeurIPS 2026\] Triage: Evaluating Prospective Metacognitive Control in LLMs under Resource Constraints](triage_evaluating_prospective_metacognitive_control_in_llms_under_resource_const.md)
- [\[ICCV 2025\] FW-Merging: Scaling Model Merging with Frank-Wolfe Optimization](../../ICCV2025/llm_nlp/fw-merging_scaling_model_merging_with_frank-wolfe_optimization.md)
- [\[NeurIPS 2026\] Diffusion-State Policy Optimization for Masked Diffusion Language Models](diffusion_state_policy_optimization_for_masked_diffusion_language_models.md)
- [\[NeurIPS 2026\] Rethinking Structured Generation: Can Graph-Based Reasoning Resolve Ambiguity?](https://en.papernotes.org/NeurIPS2026/llm_nlp/rethinking_structured_generation_can_graph-based_reasoning_resolve_ambiguity/)

</div>

<!-- RELATED:END -->

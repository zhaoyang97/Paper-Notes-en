---
title: >-
  [Paper Note] CORTEX: Learning to Share and Specialize in Dense Language Models
description: >-
  [ICLR 2027][Pretraining][Internal Modularization] CORTEX partitions dense LLM weight matrices into parameter groups and learns soft shared and domain-specialized module assignments from domain-conditioned gradients, achieving lower perplexity and stronger specialization across 160M, Qwen3-8B, and Qwen3-32B backbones without inference routing overhead.
tags:
  - ICLR 2027
  - Pretraining
  - Dense Language Models
  - Internal Modularization
  - Domain-Conditioned Gradients
date: 2026-12-19
content_hash: 65668e36048f125e
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_pretraining/cortex_learning_to_share_and_specialize_in_dense_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_pretraining/cortex_learning_to_share_and_specialize_in_dense_language_models/) for clean math rendering, diagrams, and cross-venue search.

# CORTEX: Learning to Share and Specialize in Dense Language Models

**Conference**: ICLR 2027  
**arXiv**: [2609.34449](https://arxiv.org/abs/2609.34449)  
**OpenReview**: [https://openreview.net/forum?id=eNPLqnZHfT](https://openreview.net/forum?id=eNPLqnZHfT)  
**Area**: LLM Pretraining  
**Keywords**: dense language models, internal modularization, domain-conditioned gradients, parameter sharing and specialization, interpretability metrics  
**Web**: [https://en.papernotes.org/ICLR2027/llm_pretraining/cortex_learning_to_share_and_specialize_in_dense_language_models/](https://en.papernotes.org/ICLR2027/llm_pretraining/cortex_learning_to_share_and_specialize_in_dense_language_models/)  

## TL;DR
Without modifying the dense Transformer architecture, CORTEX partitions trainable weight matrices into parameter groups and jointly learns soft shared and domain-specialized module assignments from cross-domain gradient alignment and magnitude, achieving the largest average perplexity reduction and identifiable internal modules across 160M, Qwen3-8B, and Qwen3-32B backbones.

## Background & Motivation
Large language models are trained on heterogeneous data mixtures spanning general web text, code, mathematical reasoning, biomedical literature, and legal documents. While these domains share vocabulary, syntax, and reusable computational primitives, they demand distinct abstractions and factual associations. In a fully shared dense model, conflicting gradients from different domains interfere during optimization; conversely, partitioning parameters completely across domains sacrifices cross-domain knowledge sharing and generalization.

Existing attempts to navigate this trade-off follow three directions, each leaving a gap. Explicit modular architectures such as MoE, MoM, UpIT, Self-MoE, and LoRA introduce separate expert blocks, token routers, or task-specific adapters, which alter the dense architecture or fail to jointly learn shared and specialized assignments within the existing parameter space. Multi-task gradient methods such as GradNorm, PCGrad, and CAGrad rebalance losses or project gradients dynamically at each step, but they do not form persistent internal modules. Meanwhile, mechanistic interpretability studies uncover specialized attention heads, knowledge neurons, and circuits inside dense Transformers only after training, rather than making modularization a trainable property of optimization dynamics.

This motivates a central question: can shared and specialized modularity emerge inside a dense LLM purely by shaping its learning dynamics during training? The paper approaches this by partitioning each trainable matrix along its functional axes into disjoint parameter groups and converting cross-domain gradient cosine similarity and relative gradient magnitude into differentiable utility signals. **Core idea: CORTEX jointly updates soft module assignment weights and modularly reweighted dense backbone parameters using domain-conditioned group gradients, allowing a dense LLM to learn persistent shared and domain-specialized modules with zero inference-time routing overhead.**

## Method

### Overall Architecture
CORTEX operates on a standard dense Transformer backbone, taking a multi-domain training mixture with domain labels and producing a trained dense model whose parameters are internally organized into one shared module and $K$ domain-specialized modules while executing identically to a standard dense model at inference time. At every training step, CORTEX partitions attention and FFN matrices into functional parameter groups, collects domain-conditioned group gradients across all domains, computes shared and specialized utility scores, and simultaneously updates the soft assignment parameters via an assignment loss and the dense backbone via assignment-weighted gradient aggregation. After training, two module-level metrics—the Selective Lesion Score (SLS) and Module-Domain Mutual Information ($I^{\mathrm{mod}}$)—quantify functional specialization and alignment.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Domain Mini-Batch<br/>(input, output, domain label)"] --> B["Functional Parameter-Group Partitioning<br/>Attention heads / 128 FFN channels"]
    B --> C["Domain-Conditioned Gradients & Utilities<br/>Cross-domain cosine alignment & norm share"]
    C --> D["Simultaneous Dual Updates<br/>Update soft assignments via utility loss<br/>Update dense weights via modular gradients"]
    D -->|Next training step| C
    D --> E["Trained Dense Model<br/>Zero inference routing overhead"]
    E --> F["Module-Level Interpretability & Theory<br/>Selective Lesion Score + Mutual Information"]
```

### Key Designs

**1. Functional Parameter-Group Partitioning: providing a stable allocation granularity inside a dense matrix**

Assigning modules at the scalar-weight level introduces severe optimization noise, whereas layer-level assignment collapses functional specialization within the same layer. CORTEX defines disjoint linear projection operators over each trainable weight matrix such that their supports do not overlap and their sum reconstructs the original dense matrix exactly. For Transformer backbones, attention query, key, and value matrices are split along the output axis and the output projection along the input axis into single attention heads (64 channels for 160M; 128 channels for Qwen3-8B and Qwen3-32B), while FFN input/gate/up projections (output axis) and output/down projections (input axis) are partitioned into groups of 128 intermediate channels.

On top of these parameter groups, CORTEX defines one shared module (index 0) and $M=K$ specialized modules paired one-to-one with the $K$ knowledge domains. Each parameter group carries a trainable logit vector mapped through a softmax into normalized soft assignment weights $s_{j,g,m}$ summing to 1 across modules. Each module is represented as the assignment-weighted combination of parameter groups, yielding a differentiable relaxation of discrete partitioning while keeping the physical model strictly dense.

**2. Domain-Conditioned Gradients & Utilities: separating shared from specialized groups via first-order dynamics**

Whether a parameter group should serve the shared module or a specific domain depends on how different domains try to move it during training. When all domains induce aligned update directions on a group, it captures reusable cross-domain computation and belongs to the shared module; when one domain produces a dominant gradient norm whose direction diverges from other domains, that group should specialize for that domain. Proposition 1 formalizes this intuition via a first-order Taylor expansion: under a mixture update, the first-order loss change for domain $k$ is governed by its own squared gradient norm plus cross-domain gradient inner products, where negative inner products directly reflect inter-domain interference.

At each update step with backbone weights held fixed, CORTEX collects the domain-conditioned group gradient $\mathbf{G}_{j,g,k}$ for every domain $k \in \mathcal{K}$ and computes the shared utility $u_{j,g,0}$ and specialized utility $u_{j,g,m}$ (for paired domain $\kappa(m)$):

$$u_{j,g,0} = \frac{2}{K(K-1)} \sum_{1 \le p < q \le K} \frac{\langle \mathbf{G}_{j,g,p}, \mathbf{G}_{j,g,q} \rangle_F}{\|\mathbf{G}_{j,g,p}\|_F \|\mathbf{G}_{j,g,q}\|_F}$$

$$u_{j,g,m} = \frac{\|\mathbf{G}_{j,g,\kappa(m)}\|_F}{\sum_{k' \in \mathcal{K}} \|\mathbf{G}_{j,g,k'}\|_F} - \frac{1}{K-1} \sum_{q \in \mathcal{K} \setminus \{\kappa(m)\}} \frac{\langle \mathbf{G}_{j,g,\kappa(m)}, \mathbf{G}_{j,g,q} \rangle_F}{\|\mathbf{G}_{j,g,\kappa(m)}\|_F \|\mathbf{G}_{j,g,q}\|_F}$$

Here $u_{j,g,0}$ measures average pairwise cosine similarity across all domains, while $u_{j,g,m}$ rewards parameter groups that carry a large relative gradient magnitude for domain $\kappa(m)$ while remaining unaligned with the remaining domains.

**3. Simultaneous Dual Updates: coupling learned module assignments into dense backbone optimization**

Updating soft assignment weights passively without modifying backbone updates would merely log gradient statistics rather than induce functional specialization. Once domain-conditioned gradients are accumulated across all domains for the current step, CORTEX performs two coupled updates simultaneously. Treating the utility scores as fixed targets, it updates the assignment parameters $\Psi$ via Adam to minimize the negative utility-weighted assignment loss $\mathcal{L}_{\mathrm{assign}} = -\frac{1}{\sum_j G_j}\sum_{j,g,m} s_{j,g,m} u_{j,g,m}$. In parallel, it updates each dense weight matrix using modularly reweighted domain gradients:

$$\mathbf{W}_j \leftarrow \mathbf{W}_j - \eta \sum_{g \in \mathcal{G}_j} \left( s_{j,g,0} \sum_{k \in \mathcal{K}} \pi_k \mathbf{G}_{j,g,k} + \sum_{m \in \mathcal{M}} \pi_{\kappa(m)} s_{j,g,m} \mathbf{G}_{j,g,\kappa(m)} \right)$$

Because each parameter group effectively absorbs domain $\kappa(m)$'s gradient with coefficient $s_{j,g,0} + s_{j,g,m}$, strongly shared groups integrate gradients from all domains while strongly specialized groups are driven primarily by their paired domain, suppressing conflicting cross-domain updates. Non-grouped parameters such as embeddings and normalization layers continue to use standard mixture gradients.

**4. Module-Level Interpretability & Theory: quantifying specialization, alignment, and convergence trade-offs**

To test whether learned assignments correspond to genuine functional specialization, the authors borrow lesion analysis from neuroscience and define the Selective Lesion Score (SLS). Removing the trained specialized module $m$ from the backbone yields a risk increase $\Delta^{\mathrm{les}}_{m,k}$ on domain $k$, and SLS measures how much more the target domain degrades relative to the average of all other domains:

$$\mathrm{SLS}(m, k) = \Delta^{\mathrm{les}}_{m,k} - \frac{1}{K-1} \sum_{q \in \mathcal{K} \setminus \{k\}} \Delta^{\mathrm{les}}_{m,q}$$

In addition, the authors define Module-Domain Mutual Information $I^{\mathrm{mod}} = \sum_{m,k} \mathrm{GS}_{m,k} \ln \frac{\mathrm{GS}_{m,k}}{\mathrm{GS}_m^{\mathrm{module}} \mathrm{GS}_k^{\mathrm{domain}}}$ over the normalized gradient-magnitude share $\mathrm{GS}_{m,k}$, proving in Proposition 3 that it reaches its upper bound when each module corresponds to at most one domain. Finally, Theorem 1 establishes a non-convex convergence bound for the modularized update under smoothness and bounded gradient variance: larger shared weights $s_{j,g,0}$ reduce the assignment-bias term $(1 - s_{j,g,0} - s_{j,g,m})^2$ but enlarge the second-moment update-magnitude term $(s_{j,g,0} + \sum_m \pi_{\kappa(m)} s_{j,g,m})^2$, explicitly characterizing the convergence trade-off between sharing and specialization.

### Loss & Training
All methods share the exact same token budget, optimizer update count, and learning-rate schedule selected via Dense validation NLL (linear warmup followed by cosine decay to zero). Assignment logits $\Psi$ are initialized to zero (uniform $1/7$ initial weights), stored in FP32, and optimized with Adam at a fixed learning rate of $10^{-3}$ and zero weight decay. Backbone weights are trained in bf16: the 160M synthetic model uses AdamW ($\eta=3\times 10^{-4}$, 15,360 updates, 10 seeds), while Qwen3-8B ($\eta=5\times 10^{-5}$) and Qwen3-32B ($\eta=2\times 10^{-5}$) use Adafactor without first-moment state (5,000 updates, 4 seeds, 48 samples per update with 8 samples per domain). Domain labels are used solely during training and post-hoc interpretability evaluation; at inference time, the trained dense model runs directly without routers or domain labels.

## Key Experimental Results

### Main Results
CORTEX is evaluated on a six-domain synthetic benchmark (160M decoder-only model, 10 seeds, Exact Match %) and a six-domain real text mixture (C4 general, Magicoder code, MathInstruct math, PubMed biomedical, Caselaw legal, and WinoGrande reasoning on Qwen3-8B and Qwen3-32B, 4 seeds, NLL and zero-shot downstream benchmarks) against Dense, Random (fixed random soft assignments), MoE, MoM, UpIT, and Self-MoE under matched token and update budgets.

Table 1: Synthetic benchmark EM (%) and real-domain NLL (lower is better) vs. Dense and the best baseline per domain.

| Backbone / Metric | Method | Domain 1 | Domain 2 | Domain 3 | Domain 4 | Domain 5 | Domain 6 |
|---|---|---|---|---|---|---|---|
| 160M EM (%) | Dense | 96.82 | 91.36 | 88.27 | 92.74 | 84.91 | 86.38 |
| (COPY / REV / ADD / | Best Baseline | 98.67 (MoM) | 97.84 (MoM) | 96.21 (MoM) | 96.48 (UpIT) | 90.82 (MoM) | 95.71 (Self-MoE) |
| LOOKUP / L→A / R→L) | **CORTEX** | **99.42** | **98.83** | **97.62** | **98.14** | **94.76** | **96.88** |
| Qwen3-8B NLL ↓ | Dense | 1.6766 | 1.7949 | 2.0047 | 1.8220 | 1.9425 | 1.9683 |
| (General / Code / Math / | Best Baseline | 1.6257 (UpIT) | 1.6578 (MoM) | 1.9058 (Self-MoE) | 1.7709 (UpIT) | 1.8171 (UpIT) | **1.7822** (Self-MoE) |
| Biomedical / Legal / Reasoning) | **CORTEX** | **1.6199** | **1.6096** | **1.8694** | **1.6778** | **1.7791** | 1.8258 |
| Qwen3-32B NLL ↓ | Dense | 1.4202 | 1.5311 | 1.7400 | 1.5648 | 1.6712 | 1.7221 |
| (General / Code / Math / | Best Baseline | **1.3578** (UpIT) | 1.4383 (MoE) | 1.5815 (MoM) | 1.4878 (MoE) | 1.5514 (UpIT) | 1.5597 (Self-MoE) |
| Biomedical / Legal / Reasoning) | **CORTEX** | 1.3820 | **1.4051** | **1.5798** | **1.4344** | **1.5426** | **1.5279** |

On frozen-checkpoint zero-shot downstream benchmarks (MMLU-Pro, LiveCodeBench, MATH/GSM8K, PubMedQA, LegalBench, and BBH with Qwen3 thinking disabled and greedy decoding), CORTEX surpasses the best domain-specific baseline in 9 of 12 backbone-domain pairs.

Table 2: Zero-shot downstream scores on real domains (4-seed average; best baseline in parentheses).

| Backbone | Method | MMLU-Pro (General) | LiveCodeBench (Code) | MATH/GSM8K (Math) | PubMedQA (Biomedical) | LegalBench (Legal) | BBH (Reasoning) |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | Best Baseline | 0.5785 (UpIT) | **0.3097** (MoM) | 0.3414 (Self-MoE) | 0.7220 (UpIT) | 0.6219 (UpIT) | **0.4992** (Self-MoE) |
| Qwen3-8B | **CORTEX** | **0.5900** | 0.3074 | **0.3754** | **0.7295** | **0.6472** | 0.4929 |
| Qwen3-32B | Best Baseline | **0.6732** (UpIT) | 0.3930 (MoE) | 0.5322 (MoM) | 0.7950 (MoE) | 0.6939 (UpIT) | 0.6211 (Self-MoE) |
| Qwen3-32B | **CORTEX** | 0.6641 | **0.4253** | **0.5471** | **0.8280** | **0.6974** | **0.6494** |

### Ablation Study
Table 3 evaluates removing the shared module on the 160M synthetic benchmark, and Table 4 compares CORTEX against fixed random assignments (Random) across all three backbones.

Table 3: Shared module ablation on the 160M synthetic benchmark.

| Config | PPL ↓ | NLL ↓ | EM (%) ↑ | $I^{\mathrm{mod}}$ ↑ | Avg. SLS ↑ | Note |
|---|---|---|---|---|---|---|
| CORTEX w/o Shared | 1.1302 | 0.1224 | 95.56 | 1.1182 | 0.1616 | Removing the shared module degrades accuracy and alignment |
| **CORTEX (full model)** | **1.0762** | **0.0734** | **97.61** | **1.4560** | **0.1837** | Improves EM, $I^{\mathrm{mod}}$, and SLS across all six domains |

Table 4: Modularization analysis comparing learned assignments (CORTEX) vs. fixed random assignments (Random).

| Backbone | Method | NLL ↓ | $I^{\mathrm{mod}}$ ↑ | Target Lesion $\Delta^{\mathrm{les}}$ | Other Lesion $\Delta^{\mathrm{les}}$ | Avg. Max Weight / Norm. Entropy |
|---|---|---|---|---|---|---|
| 160M | Random | 0.4082 | 1.3860 | 0.0097 | 0.0086 | — |
| 160M | **CORTEX** | **0.0734** | **1.4560** | **0.1901** | **0.0064** | 0.8755 / 0.2783 |
| Qwen3-8B | Random | 1.9179 | 1.0238 | 0.0374 | 0.0108 | — |
| Qwen3-8B | **CORTEX** | **1.7303** | **1.1534** | **0.1557** | **0.0106** | 0.8429 / 0.3542 |
| Qwen3-32B | Random | 1.6571 | 1.1996 | 0.0298 | 0.0097 | — |
| Qwen3-32B | **CORTEX** | **1.4786** | **1.3331** | **0.1657** | **0.0059** | 0.9001 / 0.2581 |

### Key Findings
- **The shared module is essential for both accuracy and specialization**: Removing the shared module on the 160M synthetic benchmark drops EM from 97.61% to 95.56%, worsens NLL from 0.0734 to 0.1224, lowers $I^{\mathrm{mod}}$ from 1.4560 to 1.1182, and reduces SLS on every single domain, showing that offloading common computation to a shared module sharpens specialized modules.
- **Domain localization holds under norm-matched controls**: Removing a CORTEX specialized module causes a large NLL spike on its paired domain while barely affecting other domains (e.g., 0.1657 Target vs. 0.0059 Other on Qwen3-32B). Under a matched-shuffle control that rescales shuffled removals to the exact same Frobenius norm, learned assignments still outperform shuffled ones in paired SLS by +0.1289 on 160M and +0.1026 on Qwen3-8B.
- **Concentrated assignments that scale to 32B**: Average maximum assignment weights reach 0.84–0.90 with low normalized entropy (0.258–0.354) across all three scales, confirming crisp soft modularization. On downstream benchmarks, paired gains reach +0.0340 on MATH/GSM8K (Qwen3-8B), +0.0330 on PubMedQA (Qwen3-32B), and +0.0323 on LiveCodeBench (Qwen3-32B).
- **Training overhead vs. inference neutrality**: Compared with Dense, CORTEX increases training step time by 18–24% and peak GPU memory by 1.46–2.30x, yet remains faster per step than MoE and MoM, uses less peak memory than MoE, and preserves identical inference latency to Dense.

## Highlights & Insights
- **Shifting from post-hoc discovery to training-time modularization**: Rather than hunting for sparse circuits after pretraining, CORTEX turns first-order gradient alignment and magnitude share into a training signal that grows identifiable shared and specialized modules inside a standard dense backbone. This unifies multi-task conflict mitigation and architectural modularity in one soft-assignment mechanism.
- **Clean utility formulation with a tight theoretical loop**: Subtracting cross-domain cosine similarity from normalized domain gradient magnitude in $u_{j,g,m}$ prevents universally high-gradient parameter groups from being misclassified as specialized; together, Proposition 1, SLS, $I^{\mathrm{mod}}$, and Theorem 1 connect motivation, evaluation, and convergence behavior cleanly.
- **Transferable training recipe**: Any heterogeneous training setting with natural group metadata—such as multilingual corpora, multimodal sources, or multi-domain continual pretraining—can adopt CORTEX's functional parameter grouping and dual updates to reduce negative transfer without deploying MoE routing infrastructure.

## Limitations & Future Work
- **Reliance on explicit domain labels**: As noted in Appendix E, estimating domain-conditioned gradients requires clean domain labels, which degrades when domains overlap heavily or lack curation. Replacing discrete labels with online clustering or soft topic discovery is a natural next step.
- **Memory and per-step domain coverage scaling**: Each optimizer step must collect gradients across all $K$ domains, increasing peak memory to 1.46–2.30x Dense; scaling $K$ from 6 to dozens of domains could make full-coverage gradient accumulation expensive.
- **Uniform mixtures and no inference speedup**: Real-domain experiments use uniform mixture weights ($\pi_k = 1/6$), leaving highly imbalanced long-tail mixtures untested. In addition, CORTEX targets training quality and interpretability rather than inference efficiency, though learned modules could later guide structured pruning or conditional activation.

## Related Work & Insights
- **vs MoE / MoM / UpIT / Self-MoE**: Explicit modular baselines add separate experts, LoRA adapters, or token-level routers that alter the model topology and add routing or load-balancing overhead; CORTEX keeps the dense architecture intact with zero inference routing overhead while delivering more balanced multi-domain NLL and downstream gains.
- **vs PCGrad / CAGrad / GradNorm / Recon**: Multi-task gradient optimizers project or reweight gradients step-by-step without learning persistent internal modules (while Recon duplicates conflicting layers and expands the network); CORTEX distills gradient alignment into persistent soft assignment weights $\Psi$ over existing dense parameters.
- **vs Mechanistic Interpretability (Knowledge Neurons / Circuits / SAEs)**: Prior interpretability studies identify functional heads or circuits post hoc without guaranteeing alignment with target domains; CORTEX actively shapes domain-aligned modularity during training and introduces SLS and $I^{\mathrm{mod}}$ to evaluate it quantitatively.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Learning internal soft modularization inside dense LLMs from domain-conditioned gradients bridges multi-task optimization and interpretability in a clean, architecture-preserving way.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong coverage across 160M, Qwen3-8B, and Qwen3-32B, six downstream benchmarks, and norm-matched shuffle controls, though ablations on group granularity, hyperparameters, and imbalanced domain mixtures are missing.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem formulation, rigorous proofs, and thorough reproducibility details in the appendices.
- Value: ⭐⭐⭐⭐☆ Offers a practical, inference-neutral training framework for multi-domain dense LLM pretraining and continual pretraining, alongside useful modularization metrics.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Tapered Language Models](tapered_language_models.md)
- [\[ICLR 2027\] Copy-Paste Language Models](copy-paste_language_models.md)
- [\[ICLR 2027\] Effective Learning Rate Governs Loss Dynamics in Language Model Pretraining](effective_learning_rate_governs_loss_dynamics_in_language_model_pretraining.md)
- [\[ICLR 2027\] Nested Sparsity for Scalable Pretraining and Continual Learning](nested_sparsity_for_scalable_pretraining_and_continual_learning.md)
- [\[ICLR 2027\] Convergent Emergence of In-Context Learning Across Modalities](convergent_emergence_of_in-context_learning_across_modalities.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] Learning to Predict Distributions over Weight Updates for Test-Time Adaptation
description: >-
  [ICLR 2027][LLM Efficiency][Distributional Hypernetwork] Proposes query-conditioned distributional hypernetworks that predict distributions over LoRA updates from a single input query, enabling stronger mean adapters and weight-space test-time scaling.
tags:
  - ICLR 2027
  - LLM Efficiency
  - Distributional Hypernetwork
  - Test-Time Adaptation
  - Weight-Space Sampling
date: 2026-12-19
content_hash: 19f6b97ac7b1b4e1
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/learning_to_predict_distributions_over_weight_updates_for_test-time_adaptation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/learning_to_predict_distributions_over_weight_updates_for_test-time_adaptation/) for clean math rendering, diagrams, and cross-venue search.

# Learning to Predict Distributions over Weight Updates for Test-Time Adaptation

**Conference**: ICLR 2027  
**arXiv**: [2610.01934](https://arxiv.org/abs/2610.01934)  
**OpenReview**: [https://openreview.net/forum?id=JXYRjlh1Wh](https://openreview.net/forum?id=JXYRjlh1Wh)  
**Area**: LLM Efficiency  
**Keywords**: distributional hypernetworks, test-time adaptation, weight-space sampling, LoRA, test-time scaling  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/learning_to_predict_distributions_over_weight_updates_for_test-time_adaptation/](https://en.papernotes.org/ICLR2027/llm_efficiency/learning_to_predict_distributions_over_weight_updates_for_test-time_adaptation/)  

## TL;DR
This paper introduces query-conditioned distributional hypernetworks that predict a probability distribution over LoRA weight updates from a single input query using a differentiable Monte Carlo objective, outperforming deterministic hypernetworks even with the predicted mean update (by up to 11.8 percentage points macro accuracy across 7 benchmarks) while enabling test-time scaling through weight-space sampling.

## Background & Motivation
Updating the parameters of a large language model (LLM) typically requires multi-step gradient descent over labeled data, which is computationally expensive and prone to catastrophic forgetting even with parameter-efficient fine-tuning such as LoRA. At test time, when only an unlabeled query is available, gradient-based test-time training (TTT) becomes brittle and slow. Hypernetworks amortize adaptation into a single forward pass, yet existing LLM hypernetworks such as Text-to-LoRA and HyperTuning still rely on auxiliary task metadata such as natural-language task descriptions, demonstrations, or explicit task identifiers.

A deeper tension arises when conditioning solely on a single query: one prompt rarely specifies a unique optimal parameter update, because diverse task-improving adapters coexist in the neighborhood of pretrained weights. A deterministic hypernetwork forced to output a single point estimate in this underdetermined space can collapse to a suboptimal average of distinct solutions. Meanwhile, mainstream test-time scaling methods keep model weights fixed and spend extra compute strictly on sampling more token sequences, overlooking the diversity available in weight space itself.

This paper investigates how much adaptation signal resides in a single query and shifts from predicting one adapter to predicting a query-conditioned distribution over plausible adapters. **Core idea: train a query-conditioned distributional hypernetwork over token-level hidden states using reparameterized Best-of-$K$ Monte Carlo optimization—parameterized either as a diagonal Gaussian over LoRA factors or as a convex-hull mixture over reference LoRAs—to obtain both a more robust mean update and a new axis of test-time scaling via weight sampling.**

## Method

### Overall Architecture
Built on top of a frozen pretrained autoregressive language model, the framework trains a separate hypernetwork that maps a single input query to a distribution over LoRA weight updates. During inference, the query is first encoded by the frozen LLM to extract its sequence of final-layer token hidden states. For every target weight matrix, the hypernetwork attends over these token states using learned layer and module embeddings, then passes the resulting representation through residual MLP blocks to predict distribution parameters (mean and spread). At test time, one can either apply the expected LoRA update for single-pass greedy decoding, or draw $K$ independent weight updates to form $K$ adapted models, decode greedily from each, and aggregate their candidate answers via Minimum Bayes Risk (MBR) decoding such as majority voting.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input query x<br/>Final-layer hidden states from frozen LLM"] --> B["Token-Level Query-Conditioned Hypernetwork<br/>Layer/module cross-attention + 8 residual MLPs"]
    B --> C["Dual LoRA Distribution Parameterizations<br/>Gaussian regression / Convex-hull mixing"]
    C -->|Training: sample K updates| D["Best-of-K Monte Carlo Training<br/>Backprop lowest-NLL sample via frozen LLM"]
    C -->|Inference: mean or K samples| E["Weight-Space Test-Time Scaling<br/>Greedy decode K adapted models + MBR/voting"]
    E --> F["Final prediction y*"]
```

### Key Designs

**1. Token-Level Query-Conditioned Hypernetwork: extracting adaptation signals without task metadata**

Prior LLM hypernetworks depend on explicit task instructions or demonstrations, which are absent for standalone queries, whereas mean-pooling the query discards fine-grained token cues. To preserve full input semantics, the method feeds the query through the frozen base LLM and projects its entire sequence of final-layer hidden states into the hypernetwork's internal dimension as keys and values. Each target matrix—indexed by its layer and module type—is represented by learned layer and module embeddings that act as the query in a cross-attention layer, allowing each adapted module to focus on different parts of the prompt. The attended features are fused via a residual connection and refined by eight residual MLP blocks and a projection head. Because the layer and module embeddings only specify *where* an update is applied, all semantic conditioning originates strictly from the query itself, producing query-specific adaptations in a single forward pass.

**2. Dual LoRA Distribution Parameterizations: modeling underdetermined updates via Gaussian regression and convex-hull mixing**

Because multiple distinct adapters can solve the same query, committing to a single deterministic point risks averaging across incompatible modes. The authors apply the reparameterization trick to transform standard Gaussian noise into query-specific LoRA updates under two complementary parameterizations. The first is a **Gaussian LoRA Regression Distribution**, where separate output heads predict the mean and covariance parameters of the LoRA factors $A$ and $B$ for every adapted matrix. Because a full covariance over millions of factor entries is intractable, the authors compare low-rank full, block-diagonal, and diagonal covariances and find that a diagonal Gaussian is both linear in parameter count and empirically strongest:

$$A = \mu_A(x) + \sigma_A(x) \odot \epsilon_A, \qquad B = \mu_B(x) + \sigma_B(x) \odot \epsilon_B, \qquad \Delta\theta_x = \frac{\alpha}{r} B A$$

With independent zero-mean noise on $A$ and $B$, the expected update equals the product of the mean factors, cleanly recovering a single deterministic adapter when sampling is disabled while enabling local exploration around it.

The second parameterization is a **Convex-Hull LoRA Mixing Distribution**, designed to keep sampled adapters inside a low-dimensional region of known useful updates. A bank of $R=50$ rank-8 reference LoRAs is first trained on the training corpus. Given a query, the hypernetwork predicts a Gaussian over $R$-dimensional mixing logits, which are passed through a softmax to yield logistic-normal weights on the simplex:

$$\pi_\Phi(x, \epsilon) = \operatorname{softmax}\!\left(\mu_{z,\Phi}(x) + L_{z,\Phi}(x)\epsilon\right), \qquad f_\Phi(x, \epsilon) = \sum_{j=1}^{R} \pi_{\Phi,j}(x, \epsilon)\,\widehat{\Delta\theta}_j$$

Crucially, rather than averaging the $A$ and $B$ factors separately—which introduces untrained cross terms $B_i A_j$ ($i \neq j$)—the implementation scales each reference $A_j$ by its mixing weight and concatenates all $A_j$ and $B_j$ along the rank dimension. This evaluates the exact convex combination as a single rank-$Rr$ LoRA product without adding parameters.

**3. Best-of-K Monte Carlo Training: preventing distribution collapse to preserve searchability**

The hypernetwork is trained end to end by backpropagating the standard language-modeling cross-entropy loss through the frozen LLM and the sampled update, updating only hypernetwork weights. However, under standard mean reduction (unbiased expected risk) or pessimistic Worst-of-$K$ reduction, a learnable variance allows the model to reduce loss simply by shrinking the variance toward zero—a failure mode the authors term *distribution collapse*, where repeated samples yield identical adapters. To keep the distribution searchable at test time, the authors adopt an optimistic Best-of-$K$ (minimum) reduction paired with antithetic noise sampling ($\epsilon$ and $-\epsilon$) to reduce gradient variance:

$$\mathcal{L}_{\text{best-of-}K}(x, y) = \min_{k \in \{1,\dots,K\}} \left[ -\log p_{\theta + f_\Phi(x, \epsilon_k)}(y \mid x) \right]$$

Only the lowest-loss sampled adapter receives the backward gradient on each step. Akin to multiple-choice learning, a small finite $K$ keeps the winning sample close enough to guide the mean while tolerating spread around it, preserving meaningful weight-space diversity without needing hand-tuned entropy or KL priors.

**4. Weight-Space Test-Time Scaling and Cross-Query Reuse: sampling adapted models and amortizing updates across prompts**

Whereas standard test-time scaling keeps weights fixed and samples multiple token sequences at nonzero temperature, the distributional hypernetwork decodes greedily ($T=0$) from $K$ independently sampled weight updates and selects the final answer via MBR decoding (which reduces to majority voting under zero-one disagreement risk). Thus, predictive diversity comes from exploring alternative adapted models rather than decoding randomness. Moreover, the generated updates capture reusable task structure: averaging the predicted mean $A$ and $B$ factors (or mixing weights) across an unlabeled first half of a benchmark produces a single fixed shared LoRA that transfers effectively to the held-out half without invoking the hypernetwork again.

### Loss & Training
Training uses approximately 1.3 million query–response pairs (~530M tokens) aggregated from NuminaMath CoT, MATH train, MathInstruct, MedMCQA (train split), Magicoder OSS Instruct 75K, and CAMEL AI, spanning math, coding, science, and medicine. Regression hypernetworks are trained for 1 epoch on this corpus; mixing hypernetworks first train 50 rank-8 reference LoRAs for 3 epochs each and then train the hypernetwork for 1 epoch with the bank frozen (so the two parameterizations have unequal training exposure and are evaluated separately). Main experiments default to LoRA rank $r=8$, diagonal Gaussian covariance, and Best-of-$K$ training, yielding hypernetworks of roughly 290M–624M parameters (including the reference bank for mixing models).

## Key Experimental Results

### Main Results
The method is evaluated across five 1B–4B base LLMs using unweighted macro accuracy (%) over seven benchmarks: GSM8K, MATH500, HumanEval, ARC-Challenge, MMLU-STEM, MedQA, and GPQA-Diamond. The table below compares single-update performance ($K=1$, using the predicted mean for distributional hypernetworks; from Figure 3 right and Table 4):

| Method | Gemma3-1B | Llama3.2-1B | Qwen3-1.7B | Llama3.2-3B | Qwen3-4B |
|--------|-----------|-------------|------------|-------------|----------|
| FullFT | 22.4 | 34.0 | 45.4 | 50.4 | 64.8 |
| LoRA ($r=8$) | 18.7 | 25.2 | 46.0 | 46.7 | 60.6 |
| MoL (top-1 routing) | 21.0 | 22.6 | 42.2 | 44.1 | 60.6 |
| Hypernet (reg.) | 17.7 | 23.3 | 41.3 | 47.4 | 61.4 |
| Dist. Hypernet mean (reg.) | 21.1 | 27.1 | 48.4 | 50.5 | 61.5 |
| Hypernet (mix.) | 19.5 | 36.3 | 50.1 | **56.6** | **67.1** |
| Dist. Hypernet mean (mix.) | **31.3** | **38.9** | **55.7** | 56.0 | 65.3 |

For test-time scaling, deterministic methods sample $K$ outputs via token sampling at $T=0.8$ from fixed weights (T), while distributional hypernetworks sample $K$ weight updates with greedy decoding at $T=0$ (W), both aggregated by majority voting. Below are representative macro accuracy (%) results at $K=1/8/32$ (Table 5):

| Model | Method (Sampling) | $K=1$ | $K=8$ | $K=32$ |
|-------|-------------------|-------|-------|--------|
| Qwen3-1.7B | FullFT (T) | 42.1 | 55.5 | 61.3 |
| Qwen3-1.7B | Reg. Det. (T) | 41.4 | 54.0 | 56.7 |
| Qwen3-1.7B | Reg. Dist. (W) | 50.4 | 58.4 | 59.9 |
| Qwen3-1.7B | Mix. Det. (T) | 53.1 | 61.9 | 63.3 |
| Qwen3-1.7B | Mix. Dist. (W) | 55.1 | 61.2 | 61.0 |
| Gemma3-1B | FullFT (T) | 21.5 | 34.4 | 38.3 |
| Gemma3-1B | Reg. Det. (T) | 21.1 | 31.9 | 36.8 |
| Gemma3-1B | Reg. Dist. (W) | 24.4 | 35.1 | 37.7 |
| Gemma3-1B | Mix. Det. (T) | 21.4 | 31.8 | 35.7 |
| Gemma3-1B | Mix. Dist. (W) | **28.2** | **38.7** | **41.1** |
| Qwen3-4B | FullFT (T) | 61.0 | 68.1 | 70.3 |
| Qwen3-4B | Reg. Det. (T) | 59.0 | 67.9 | 68.3 |
| Qwen3-4B | Reg. Dist. (W) | 61.0 | 67.2 | 66.9 |
| Qwen3-4B | Mix. Det. (T) | 68.8 | 71.7 | 72.4 |
| Qwen3-4B | Mix. Dist. (W) | 66.8 | 70.1 | 71.1 |

### Ablation Study
Appendices D.2 and F analyze hypernetwork capacity, covariance structure, and training loss reduction. The table below summarizes how hypernetwork parameter count interacts with weight-sampling budget (Table 3, accuracy %):

| Base Model | Hypernet Size | $K=1$ | $K=8$ | $K=64$ | Note |
|------------|---------------|-------|-------|--------|------|
| Qwen3-1.7B | 25M | 44.7 | 51.9 | 53.3 | Smaller hypernet lags at $K=1$ but catches up under sampling |
| Qwen3-1.7B | 100M | 45.3 | 53.0 | 53.7 | Strong jump from $K=1$ to $K=8$ |
| Qwen3-1.7B | 500M | 44.5 | 53.2 | 53.9 | Capacity gains diminish as $K$ grows |
| Qwen3-1.7B | 1B | 46.7 | 53.5 | 54.2 | +2.0% over 25M at $K=1$, shrinking to +0.9% at $K=64$ |
| Qwen3-4B | 25M | 51.3 | 60.1 | 61.2 | 25M hypernet with $K=64$ nearly matches 1B hypernet |
| Qwen3-4B | 100M | 50.1 | 60.5 | 61.3 | Sampling budget offsets smaller hypernetwork capacity |
| Qwen3-4B | 500M | 54.1 | 61.4 | 61.8 | Notable boost in single-sample accuracy |
| Qwen3-4B | 1B | 55.8 | 61.4 | 62.1 | +4.5% over 25M at $K=1$, shrinking to +0.9% at $K=64$ |

In covariance ablations (8 benchmarks at $K=8$), diagonal covariance achieves ~75% mean accuracy versus 74% for block-diagonal and 68% for low-rank full covariance. In objective ablations, Best-of-$K$ maintains substantially higher oracle accuracy as $K$ scales than mean or Worst-of-$K$ reductions, which contract predicted variance.

### Key Findings
- **Distributional training acts as a curvature regularizer**: Even when decoding only with the predicted mean, distributional hypernetworks outperform deterministic counterparts on smaller models (e.g., Qwen3-1.7B regression rises from 41.3% to 48.4%; Gemma3-1B mixing jumps from 19.5% to 31.3%). Zero-mean weight perturbations during training implicitly penalize high-curvature regions, guiding the predicted mean toward flatter, more robust weight neighborhoods.
- **Weight sampling shines most on smaller models and low-to-mid budgets**: On Gemma3-1B and Qwen3-1.7B, weight sampling consistently outperforms deterministic token sampling; on Qwen3-4B, however, deterministic mixing with token sampling reaches 72.4% at $K=32$ versus 71.1% for distributional weight sampling.
- **Test-time weight sampling substitutes for hypernetwork scale**: Scaling the hypernetwork from 25M to 1B adds 4.5 points at $K=1$ on Qwen3-4B, but only 0.9 points at $K=64$, indicating that lightweight hypernetworks paired with weight sampling offer a strong accuracy-to-memory tradeoff.
- **Generation beats static adapters as task diversity increases**: Across 4 to 512 training domains (Appendix E), a single shared LoRA degrades rapidly on unseen domains as diversity grows, whereas hypernetwork-generated updates widen their lead over both shared LoRA and static MoL routing. Placement ablations also confirm that adapting MLP projections yields larger gains than attention alone, mirroring standard LoRA behavior.

## Highlights & Insights
- **Opening weight space as a new test-time scaling axis**: Rather than relying exclusively on stochastic decoding from fixed parameters, sampling multiple specialized LoRAs with greedy decoding provides a complementary source of inference-time diversity.
- **Clean diagnosis of distribution collapse via Best-of-$K$**: Distinguishing variance collapse from generative mode collapse clarifies why naive Monte Carlo expected risk shrinks spread; Best-of-$K$ preserves searchability without extra KL or entropy hyperparameters and aligns training directly with test-time selection.
- **Exact cross-term-free mixture LoRA implementation**: Appendix C computes the weighted sum of $R$ reference LoRAs via a single concatenated product $B_{\mathrm{cat}} A_{\mathrm{cat}}$, avoiding the untrained $B_i A_j$ cross terms introduced by naive factor averaging (as in LoRAHub)—a clean trick reusable in any dynamic adapter composition system.
- **Dual-mode deployment (per-query and shared reuse)**: Averaging predicted updates over unlabeled prompts yields a fixed shared adapter that transfers to unseen queries without re-running the hypernetwork, bridging instance-level and task-level adaptation.

## Limitations & Future Work
- **Limited model scale and memory footprint**: Experiments cover only 1B–4B base models, while the hypernetworks add 290M–624M parameters in memory (30%–60% of a 1B model). Scaling behavior and memory efficiency for 7B–70B LLMs remain untested.
- **Diminishing returns on larger base models**: In the mixing setting on Llama3.2-3B and Qwen3-4B, the distributional mean slightly trails the deterministic hypernetwork (56.0% vs. 56.6% and 65.3% vs. 67.1%), and pure weight sampling does not surpass token sampling on Qwen3-4B, suggesting that larger models may need hybrid weight-plus-token sampling.
- **Minor reporting inconsistencies and unmatched compute**: The introduction mentions 9 benchmarks (4.6–11.7% gains), whereas Section 5 reports macro averages over 7 benchmarks (and Appendix F.1 mentions 8). Additionally, the mixing hypernetwork benefits from 3 epochs of reference LoRA pretraining before hypernetwork training, preventing a strict compute-matched comparison against regression.
- **Future directions**: Combining weight sampling with token sampling in a joint 2D test-time scaling budget, designing parameter-efficient hypernetwork heads for large LLMs, and pairing weight sampling with verifiers or reward models to exploit its higher oracle coverage.

## Related Work & Insights
- **vs Text-to-LoRA (T2L) / HyperTuning**: Prior LLM hypernetworks condition on natural-language task descriptions or demonstrations and output a single point estimate; this work removes all task-level metadata and predicts a distribution from a single query, trading explicit task guidance for broader applicability and test-time weight sampling.
- **vs Test-Time Training (TTT / SLOT)**: TTT performs gradient-based optimization on a self-supervised objective at inference time, incurring backward-pass and optimizer overhead; distributional hypernetworks amortize adaptation offline into one forward pass, offering much lower latency at the cost of dependence on offline training coverage.
- **vs BLoB / Laplace-LoRA / DiffLoRA**: Bayesian LoRA and diffusion-based LoRA generators either estimate uncertainty around a fitted task-level adapter or reconstruct previously trained adapters; this paper learns a query-conditioned distribution end to end through the frozen LLM loss and actively samples it for multi-model inference.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Combining single-query hypernetworks with weight-space distributional sampling opens a compelling new axis for test-time scaling.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Broad evaluation across 5 models, 7 benchmarks, and thorough ablations on covariance, objectives, capacity, and cross-query reuse, though 7B+ models and joint weight+token sampling are missing.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, intuitive math, and detailed appendices, with only minor inconsistency in benchmark counts between the intro and main tables.
- Value: ⭐⭐⭐⭐☆ Practical blueprint for gradient-free test-time adaptation and compute allocation, especially relevant to multi-domain serving and dynamic LoRA composition.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] MoETTA: Test-Time Adaptation Under Mixed Distribution Shifts with MoE-LayerNorm](../../AAAI2026/llm_efficiency/moetta_test-time_adaptation_under_mixed_distribution_shifts_with_moe-layernorm.md)
- [\[ICLR 2027\] LT2: Linear-Time Looped Transformers](lt2_linear-time_looped_transformers.md)
- [\[ICLR 2026\] In-Place Test-Time Training](../../ICLR2026/llm_efficiency/in-place_test-time_training.md)
- [\[ICLR 2026\] LoRAGen: Structure-Aware Weight Space Learning for LoRA Generation](../../ICLR2026/llm_efficiency/loragen_structure-aware_weight_space_learning_for_lora_generation.md)
- [\[ICLR 2026\] Test-Time Training Done Right](../../ICLR2026/llm_efficiency/test-time_training_done_right.md)

</div>

<!-- RELATED:END -->

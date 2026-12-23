---
title: >-
  [Paper Note] HARP: Efficient Data Selection for Finetuning Large Language Models
description: >-
  [ICLR 2027][LLM Efficiency][Data Selection] Hierarchical active region pruning evaluates only representative leaves with empirical Bayes shrinkage and complementary domain envelopes, reaching 64.2% mean accuracy across 36 LLM fine-tuning settings using ~9x fewer samples than 10k-budget baselines.
tags:
  - ICLR 2027
  - LLM Efficiency
  - Data Selection
  - Hierarchical Clustering
  - Empirical Bayes
date: 2026-12-19
content_hash: 362f775e45038cfa
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/harp_efficient_data_selection_for_finetuning_large_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/harp_efficient_data_selection_for_finetuning_large_language_models/) for clean math rendering, diagrams, and cross-venue search.

# HARP: Efficient Data Selection for Finetuning Large Language Models

**Conference**: ICLR 2027  
**arXiv**: [2606.07690](https://arxiv.org/abs/2606.07690)  
**OpenReview**: [https://openreview.net/forum?id=ntDX6zio1N](https://openreview.net/forum?id=ntDX6zio1N)  
**Area**: LLM Efficiency  
**Keywords**: LLM Fine-Tuning, Data Selection, Hierarchical Clustering, Empirical Bayes, Subset Optimization  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/harp_efficient_data_selection_for_finetuning_large_language_models/](https://en.papernotes.org/ICLR2027/llm_efficiency/harp_efficient_data_selection_for_finetuning_large_language_models/)  

## TL;DR
This paper introduces HARP (Hierarchical Active Region Pruning), a train-based data selection framework that organizes fine-tuning pools into a node–leaf hierarchy, evaluates only representative leaves with empirical Bayes shrinkage, and dynamically selects an optimal prefix via conservative or expansive domain envelopes—achieving 64.2% mean accuracy across 36 settings while using roughly 9× fewer examples than 10k-budget baselines and 75× fewer than full fine-tuning.

## Background & Motivation
Supervised fine-tuning (SFT) is essential for adapting pretrained large language models (LLMs) to follow instructions and excel on downstream tasks, yet real-world SFT corpora are heavily contaminated with redundancy, near-duplicates, low-signal instances, and distributionally misaligned examples; prior work such as LIMA demonstrates that a compact, high-quality subset can match or outperform full-dataset fine-tuning. Existing data selection methods split into two camps. Train-free selectors—such as n-gram importance resampling (DSIR), dataset quantization (DQ), and embedding-based clustering or quality heuristics—scale effortlessly before training, but rely on proxy signals like embedding similarity that frequently misalign with actual downstream task accuracy. Train-based selectors—such as gradient influence estimation (LESS), policy-gradient influence for non-differentiable metrics (NICE), and Shapley-style cluster refinement (SHED)—directly reflect downstream utility, but incur prohibitive cost from repeated train–evaluate cycles or per-example gradient datastores.

The central tension lies between **downstream objective alignment** and **selection cost**: bypassing training dynamics risks selecting proxy-aligned yet accuracy-degrading data (especially in noisy pools), whereas exhaustively training and evaluating fine-grained candidates scales combinatorially and can cost more than full fine-tuning itself. Moreover, rigid fixed-budget selection (e.g., always taking 10,000 examples) forces selectors to include harmful examples when the useful subset is smaller than the budget.

This paper attacks the problem through local geometric smoothness and first-order utility modeling: if semantically coherent regions of the training pool exhibit smooth fine-tuning utility, one need only measure a few representative regions, statistically shrink and extrapolate those signals across the pool, and explicitly separate redundant gains from cumulative harms during subset assembly. **Core idea: organize the candidate pool into a two-level node–leaf hierarchy, directly fine-tune and evaluate only a small set of representative leaves to infer all leaf main effects via kernel interpolation and empirical Bayes shrinkage, and select the best feasible prefix under two complementary domain-wise envelopes (conservative HARP-C and expansive HARP-E).**

## Method

### Overall Architecture
Given a candidate training pool $\mathcal{D}$ and a maximum example budget $B$, HARP seeks a subset maximizing task-averaged downstream utility $U(A)$ through three sequential stages. First, it constructs a two-level node–leaf hierarchy over normalized example embeddings using coverage-oriented anchor partitioning, replacing individual examples with size-constrained leaves as atomic selection units. Second, it samples a small number of representative leaves per parent node, measures their domain-wise main effects via lightweight 1-epoch fine-tuning on a fixed multi-domain validation set, and extrapolates utility estimates to unmeasured leaves using cosine-kernel interpolation followed by empirical Bayes shrinkage. Finally, it aggregates leaf main effects over active domains via two complementary envelopes—HARP-C (conservative coverage) and HARP-E (expansive additive)—greedily ranks leaves by marginal gain, and outputs the highest-scoring feasible prefix for final 3-epoch fine-tuning.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Candidate Training Pool & Fixed Validation Set<br/>(Multi-domain partition + base model reference)"] --> B["Hierarchical Node–Leaf Construction<br/>Farthest-first anchor partitioning + leaf size bounds"]
    B --> C["Representative Main-Effect Estimation & Empirical Bayes Shrinkage<br/>Measure R leaves/node → kernel interpolation → EB posterior"]
    C --> D["Complementary Domain Envelopes & Best-Prefix Greedy Selection<br/>HARP-C conservative coverage / HARP-E expansive additive"]
    D --> E["Optimal Prefix Subset<br/>(Dynamic early stopping ≤ B for 3-epoch fine-tuning)"]
```

### Key Designs

**1. Hierarchical Node–Leaf Construction: compressing the candidate space into coherent geometric units**

Evaluating individual examples incurs both $N$ train–evaluate queries and severe gradient variance. HARP embeds all training examples into normalized vectors and builds a two-level hierarchy via coverage-oriented anchor partitioning: the first anchor is chosen closest to the subset centroid, subsequent anchors are picked by farthest-first cosine distance from previously chosen anchors, and every example is assigned to its nearest anchor by cosine similarity. Applying this procedure once creates coarse parent nodes that define local neighborhoods for sharing utility information, and applying it inside each parent creates atomic leaf units.

To keep selection units both homogeneous and statistically stable under fine-tuning, HARP recursively splits any group exceeding the maximum leaf size $C_{\max}$ and merges leaves smaller than the minimum target $C_{\min}$ into their nearest valid sibling by centroid similarity. This construction bounds the exhaustive leaf-level query count to $G \le N / C_{\min}$ while ensuring each leaf contains enough examples to yield a reliable fine-tuning signal and preserve local smoothness within its parent node.

**2. Representative Main-Effect Estimation & Empirical Bayes Shrinkage: extrapolating utility from a few measured leaves**

Measuring all $G$ leaves remains expensive, so HARP defines each leaf's centered main effect on validation domain $d$ as $\phi_g(d) = u_d(\mathcal{L}_g) - v_0(d)$, the utility shift relative to the untuned base model. Within every nonempty parent node, HARP selects at most $R$ representative leaves (default $R=3$) via size stratification and farthest-first sampling over leaf mean embeddings. Each representative undergoes 1-epoch LoRA fine-tuning and full validation scoring, cutting total train–evaluate iterations from $G$ down to $Q = \sum_p |\mathcal{R}_p| \le PR$.

For an unmeasured leaf $g$, HARP computes a local estimate $\widetilde{y}_g(d) = \sum_{r \in \mathcal{R}_{p(g)}} \alpha_{g,r} y_r(d)$ by weighting same-parent representatives with a normalized exponential cosine-similarity kernel $\kappa(\bar{z}_g, \bar{z}_r) = \exp(\nu(\bar{z}_g)^\top \nu(\bar{z}_r)/\lambda)$. Because small representative sets can still suffer high variance when the effective support $n_{\mathrm{eff}}(g) = 1/\sum_r \alpha_{g,r}^2$ is low, HARP applies normal–normal empirical Bayes shrinkage toward the global measured-effect mean $\mu_0(d)$:

$$\widehat{\phi}_g(d) = \rho_g(d)\widetilde{y}_g(d) + (1 - \rho_g(d))\mu_0(d), \qquad \rho_g(d) = \frac{\tau^2(d)}{\tau^2(d) + \sigma_{p(g)}^2(d)/n_{\mathrm{eff}}(g)}$$

where $\tau^2(d)$ and $\sigma_{p(g)}^2(d)$ are across-node and within-node variances, while directly measured leaves retain $\widehat{\phi}_g(d) = y_g(d)$. Under local Lipschitz smoothness, interpolation bias and variance are provably bounded, and conjugate shrinkage guarantees no higher integrated MSE than the unshrunk estimate. HARP then retains active domains $\mathcal{A}_{\mathrm{dom}} = \{d : \max_g |\widehat{\phi}_g(d)| > \epsilon_{\mathrm{dom}}\}$—keeping both strong gains and strong harms active—and normalizes their weights $w_d$.

**3. Complementary Domain Envelopes & Best-Prefix Greedy Selection: balancing redundancy control against complementary gains**

Summing leaf main effects naively over-credits redundant leaves that improve the same domain, whereas crediting only one leaf per domain can under-value genuinely complementary regions. Splitting estimated effects into positive parts $\widehat{\phi}_g^+(d)=\max(\widehat{\phi}_g(d),0)$ and harms $\widehat{\phi}_g^-(d)=\max(-\widehat{\phi}_g(d),0)$, HARP defines two clipped domain-wise first-order envelopes weighted by $w_d$ (with base reference $b_d = v_0(d)$):

$$\widehat{y}_d^{\mathrm{C}}(S) = \mathrm{clip}_{[0,1]}\!\left(b_d + \max_{g \in S}\widehat{\phi}_g^+(d) - \sum_{g \in S}\widehat{\phi}_g^-(d)\right), \qquad \widehat{y}_d^{\mathrm{E}}(S) = \mathrm{clip}_{[0,1]}\!\left(b_d + \sum_{g \in S}\widehat{\phi}_g(d)\right)$$

**HARP-C (conservative coverage envelope)** credits only the single strongest positive leaf per domain while accumulating all estimated harms, aggressively curbing redundancy and negative transfer. **HARP-E (expansive additive envelope)** sums signed main effects so multiple complementary leaves within a domain can all contribute positive utility. Both variants greedily add the feasible leaf maximizing marginal envelope gain under budget $B$, then return the **best-scoring prefix** $\widehat{S}_X = S_{k^\star}$ rather than filling the budget. This dynamic early stopping naturally yields compact subsets whenever marginal harms begin to outweigh gains. Theorems 1 and 2 establish first-order stability: when any feasible set has at most $K$ leaves and main-effect estimation error is bounded by $\eta$, envelope estimation error is at most $(K+1)\eta$ for HARP-C and $K\eta$ for HARP-E, bounding suboptimality by $2\epsilon_X + 2\delta_X + \epsilon_{\mathrm{opt}}$.

### Loss & Training
All experiments fine-tune three pretrained base models—Llama-3.1-8B-Base, Qwen3-4B-Base, and Qwen3-8B-Base—using LoRA ($r=16$, $\alpha=32$, dropout 0.05 across all linear projections) with AdamW, learning rate $2\times 10^{-4}$, and effective batch size 16. Representative leaf measurement runs for **1 epoch**, while final fine-tuning runs for **3 epochs** averaged over three random seeds $\{42, 1, 2\}$. Default HARP hyperparameters are $C_{\max}=L=1024$, $C_{\min}=\lfloor L/4\rfloor=256$, $R=3$ representatives per parent, empirical Bayes prior variance $\tau^2(d)=0.01$, SE floor $10^{-3}$, and budget cap $B=10{,}000$. Sequence-length prefilters are capped at 512 (Self-Instruct), 1,024 (WizardLM), and 2,048 (Tulu-3). MMLU and ARC-Challenge are scored by option-letter first-token log-probabilities; GSM8K and MATH-500 use greedy vLLM decoding (temperature 0, max 512 new tokens) with exact answer-string matching.

## Key Experimental Results

### Main Results
Evaluation spans 3 base models × 3 SFT training pools (noisy Self-Instruct ~82k, clean WizardLM-70k, mixed-domain Tulu-3 100k subset) × 4 reasoning benchmarks (MMLU, ARC-Challenge, GSM8K, MATH-500) = 36 settings. Budgeted baselines always train on all 10,000 examples, whereas HARP dynamically selects its best prefix within the 10,000 cap.

| Method | 36-Setting Mean Acc. (%) | Best Ranked Cells (/36) | Selected Examples (Median / Mean) | Compression vs. Full FT |
|--------|-------------------------:|------------------------:|----------------------------------:|------------------------:|
| Base (untuned) | 50.0 | — | 0 | — |
| Random | 56.7 | — | 10,000 | 8.2× |
| Full FT | 54.7 | — | 81,674 (mean) | 1.0× |
| DQ | 45.7 | 0 | 10,000 | 8.2× |
| LESS | 51.6 | 0 | 10,000 | 8.2× |
| SHED-O | 52.5 | 2 | 10,000 | 8.2× |
| DSIR | 56.0 | 1 | 10,000 | 8.2× |
| SHED | 56.4 | 0 | 10,000 | 8.2× |
| NICE (Prev. SOTA) | 59.3 | 10 | 10,000 | 8.2× |
| **HARP-E (Ours)** | 63.5 | 11 | 2,752.5 / 4,106 | 19.9× |
| **HARP-C (Ours)** | **64.2** | **13** | **735.5 / 1,087** | **75.1×** |

Note: Among ranked data selectors (excluding Base, Random, and Full FT), HARP-C (13 cells) and HARP-E (11 cells, including one tie on Llama-8B/SI/MMLU) achieve the top result in **23/36 (64%)** settings. Broken down by training pool, HARP-C dominates noisy Self-Instruct with **59.7%** mean accuracy vs. 56.4% for HARP-E—for instance reaching **76.2%** on Qwen3-8B/SI/GSM8K where NICE collapses to 16.8% and Full FT drops to 8.8% (from a 75.2% Base). On clean WizardLM, both variants tie at **67.1%** (vs. 66.4% for NICE); on diverse Tulu-3, HARP-E reaches **67.1%**, outperforming HARP-C (65.7%) and nearly matching NICE (67.3%).

### Ablation Study
Ablations on Qwen3-4B-Base with WizardLM (3 seeds) isolate hierarchy partitioning, leaf size cap $L$, and representatives per parent $R$:

| Ablation Axis | Configuration | Key Metric Change (Qwen3-4B + WizardLM) | Note |
|---------------|---------------|-----------------------------------------|------|
| Hierarchy partitioning | Geometric grouping vs. Random | MATH: HARP-C **49.1 vs. 44.9** (+4.2); HARP-E **47.4 vs. 42.9** (+4.5) | **+1.3** mean gain across 4 benchmarks and both variants; preserves local smoothness for interpolation |
| Leaf size cap $L$ | $L=256 \to 1024$ (range 256–4096) | HARP-C: GSM8K **83.0 → 88.3** (+5.3), MATH **45.9 → 49.1** (+3.2) | MMLU/ARC stay within 0.9 pts; $L=1024$ peaks on math, avoiding small-leaf variance and large-leaf coarseness |
| Representatives $R$ | $R \in \{1, 3, 5, 8, 10\}$ | MMLU/ARC stay within **≤ 0.5** pts of $R=3$ | Larger $R$ gives no consistent math gain, validating interpolation + EB shrinkage at default $R=3$ |

### Key Findings
- **Dynamic best-prefix selection drives both data efficiency and noise immunity**: HARP-C never hits the 10,000-example cap across all 36 cells (averaging 1,087 examples, range 125–5,467), while HARP-E hits the cap in only 6/36 cells (averaging 4,106). On noisy Self-Instruct, forced 10k or full-pool training triggers catastrophic degradation on Qwen3 math benchmarks (e.g., Qwen3-4B/SI/GSM8K falls from 70.8% Base to 6.8% Full FT and 14.7% NICE), whereas HARP-C accumulates harms and stops early to reach 75.1%.
- **Complementary envelopes match distinct data regimes**: When noise and redundancy dominate (Self-Instruct), HARP-C's conservative max-gain / sum-harm envelope excels (59.7% vs. 56.4%). When the pool is cleaner and spans diverse complementary skills (Tulu-3), HARP-E's additive envelope captures multi-leaf synergy and surpasses HARP-C (67.1% vs. 65.7%).
- **Geometric locality and balanced leaf granularity govern extrapolation quality**: Random partitioning mixes heterogeneous examples inside parent nodes, breaking local smoothness and hurting both interpolation and greedy ranking. Raising $L$ from 256 to 1,024 stabilizes math utility estimates, while larger leaves (2,048–4,096) coarsen selection without consistent gains.

## Highlights & Insights
- **Bridging objective alignment and scalability via two-level hierarchy + empirical Bayes shrinkage**: Extrapolating 1-epoch representative leaf measurements with cosine-kernel interpolation and conjugate shrinkage keeps selection directly aligned with non-differentiable downstream accuracy while reducing train–evaluate iterations from $O(N)$ to $Q \le PR$.
- **Asymmetric modeling of redundant gains vs. cumulative harms**: HARP-C's design—taking a $\max$ over positive effects while summing all negative effects—matches real fine-tuning dynamics where repeated beneficial patterns saturate quickly while harmful or format-breaking data steadily degrades performance, enabling principled early stopping via best-prefix selection.
- **Transferable blueprint**: The pipeline of geometric partitioning, representative probing, empirical Bayes extrapolation, and asymmetric gain/harm envelope selection can transfer directly to preference-data curation (DPO/RLHF), pretraining domain mixture optimization, and RAG corpus pruning wherever downstream evaluation is expensive or non-differentiable.

## Limitations & Future Work
- **Dependence on a domain-partitioned validation set**: Each representative leaf requires a full pass over the validation set $\mathcal{E}$ ($Q+1$ evaluations total), and the envelopes rely on meaningful domain partitions; performance may degrade when validation data is scarce or domain structure is poorly defined.
- **First-order approximation omits higher-order leaf interactions**: Both envelopes aggregate singleton leaf main effects and cannot capture synergistic combinations of leaves that only help jointly; the paper also omits wall-clock runtime measurements comparing HARP directly against LESS and NICE.
- **Single-target selection and model scale**: Experiments target one benchmark at a time on 4B–8B base models; future work could combine HARP with proxy models or subsampled validation to reduce $T_{\mathrm{eval}}(|\mathcal{E}|)$, and extend the framework to multi-task joint selection and 70B-scale LLMs.

## Related Work & Insights
- **vs LESS (Xia et al., 2024)**: LESS builds a per-example low-rank gradient datastore ($O(N \cdot T_\nabla)$) and ranks examples by gradient similarity to target validation loss, which relies on differentiable loss proxies; HARP directly measures leaf utility on non-differentiable downstream metrics and beats LESS by over 12 points on average (64.2% vs. 51.6%).
- **vs NICE (Wang et al., 2025)**: NICE extends influence estimation to non-differentiable metrics via policy-gradient approximations and is the strongest baseline (59.3%), yet still scales linearly with $N$ and uses the full 10k budget; HARP decouples measurement count from $N$ via hierarchical representatives and avoids noisy-pool collapse via best-prefix stopping, gaining +4.9 points with ~9× fewer examples.
- **vs SHED (He et al., 2024)**: SHED also clusters data before running Shapley-style cluster evaluations, but must evaluate across all $K_c$ clusters; HARP evaluates only a small representative subset per parent node and extrapolates via empirical Bayes shrinkage, outperforming SHED by +7.8 points (64.2% vs. 56.4%).

## Rating
- Novelty: ⭐⭐⭐⭐☆ Clean synthesis of hierarchical representative probing, empirical Bayes shrinkage, and asymmetric gain/harm envelopes backed by first-order stability guarantees.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong 36-setting, 3-seed evaluation across 3 models, 3 SFT pools, and 4 reasoning benchmarks with targeted ablations, though lacking wall-clock runtime comparisons and multi-task joint selection tests.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, rigorous notation table, complete proofs, and well-structured empirical analysis.
- Value: ⭐⭐⭐⭐⭐ Delivers large accuracy gains and strong noise resilience while cutting fine-tuning data by 9×–75×, making it directly useful for practical LLM post-training pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Neuron-Aware Data Selection in Instruction Tuning for Large Language Models](../../ICLR2026/llm_efficiency/neuron-aware_data_selection_in_instruction_tuning_for_large_language_models.md)
- [\[ICLR 2026\] PLoP: Precise LoRA Placement for Efficient Finetuning of Large Models](../../ICLR2026/llm_efficiency/plop_precise_lora_placement_for_efficient_finetuning_of_large_models.md)
- [\[ICLR 2027\] On the SPOT: Enhancing Speculative Decoding for Diffusion Language Models via Commit-Order Prediction](on_the_spot_enhancing_speculative_decoding_for_diffusion_language_models_via_com.md)
- [\[ICLR 2027\] MELINOE: Fine-Tuning Enables Memory-Efficient Inference for Mixture-of-Experts Models](melinoe_fine-tuning_enables_memory-efficient_inference_for_mixture-of-experts_mo.md)
- [\[EMNLP 2026\] MemDefrag: Latent Memory Defragmentation for Large Language Models](../../EMNLP2026/llm_efficiency/memdefrag_latent_memory_defragmentation_for_large_language_models.md)

</div>

<!-- RELATED:END -->

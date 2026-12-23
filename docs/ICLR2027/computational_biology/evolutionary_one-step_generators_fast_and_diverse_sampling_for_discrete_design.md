---
title: >-
  [Paper Note] Evolutionary One-Step Generators: Fast and Diverse Sampling for Discrete Design
description: >-
  [ICLR 2027][Computational Biology][One-Step Discrete Generation] EGO trains compact one-step discrete graph generators directly on hard-decoded outputs via antithetic low-rank evolution strategies with shared Gumbel noise, achieving 50x-200x higher valid-unique yield per dense FLOP on molecular benchmarks and 10.05x more filter-passing scaffold completions at matched time.
tags:
  - ICLR 2027
  - Computational Biology
  - One-Step Discrete Generation
  - Evolution Strategies
  - Molecular Graph Generation
date: 2026-12-19
content_hash: fe5e645d6de82547
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/computational_biology/evolutionary_one-step_generators_fast_and_diverse_sampling_for_discrete_design/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/computational_biology/evolutionary_one-step_generators_fast_and_diverse_sampling_for_discrete_design/) for clean math rendering, diagrams, and cross-venue search.

# Evolutionary One-Step Generators: Fast and Diverse Sampling for Discrete Design

**Conference**: ICLR 2027  
**arXiv**: [2610.08367](https://arxiv.org/abs/2610.08367)  
**OpenReview**: [https://openreview.net/forum?id=ncIgYIZi4s](https://openreview.net/forum?id=ncIgYIZi4s)  
**Area**: Computational Biology  
**Keywords**: One-Step Discrete Generation, Evolution Strategies, Molecular Graph Generation, Scaffold Completion, Candidate Library Diversity  
**Web**: [https://en.papernotes.org/ICLR2027/computational_biology/evolutionary_one-step_generators_fast_and_diverse_sampling_for_discrete_design/](https://en.papernotes.org/ICLR2027/computational_biology/evolutionary_one-step_generators_fast_and_diverse_sampling_for_discrete_design/)  

## TL;DR
This paper introduces EGO (Evolutionary Generators with One-step inference), a framework that trains compact one-step discrete graph generators directly on hard-decoded structures using antithetic low-rank evolution strategies with shared Gumbel noise, yielding substantially more distinct qualifying candidates across molecular generation, scaffold completion, and neural architecture search in a single forward pass.

## Background & Motivation
In discrete design workflows such as drug-discovery compound library construction, molecular scaffold completion, and neural architecture search (NAS), downstream screening requires a finite pool of distinct, qualifying candidates under tight proposal and compute budgets rather than an endless stream of repetitive plausible samples. Prevailing discrete graph generators rely on multi-step iterative denoising (e.g., DiGress, DeFoG, Cometh) or autoregressive decoding (e.g., GraphARM, G2PT, MoLeR), whose high per-sample cost caps how many proposals can be screened in a fixed time window. Conversely, one-step generators emit a full graph in a single network evaluation, yet struggle to maintain both chemical validity and distinct candidate yield (for instance, MolGAN reaches 98.1% validity on QM9 but only 10.4% uniqueness).

The core tension is that many criteria determining whether a discrete proposal is genuinely usable—connectivity, valence validity, local chemical patterns, exact deduplication, and history-dependent exploration rewards—are only defined on hard-decoded discrete structures and cannot be backpropagated through categorical sampling. Existing gradient-based workarounds each carry structural drawbacks: continuous relaxations (Soft / Gumbel-Softmax) optimize a differentiable surrogate that diverges from hard-output utility and often collapses onto repeated valid modes; straight-through estimators (STE) substitute soft derivatives whose direction does not match the true expected hard-objective gradient; and score-function estimators (REINFORCE / RLOO) can consume hard rewards directly but still exhibit unfavorable optimization dynamics in large combinatorial spaces.

This paper decouples deployment inference cost from how hard objectives are optimized: because inference only needs a single compact generator pass, population-based derivative-free evaluation can be spent during training to shape the proposal distribution directly without hand-crafting differentiable surrogates. **Core idea: formulate discrete design as finite-budget distinct valid yield maximization and train one-step discrete generators with EGO, using antithetic rank-one evolution strategies under shared sampling noise to optimize hard-graph Energy/Drift distribution matching, structural penalties, and a history-dependent rarity reward.**

## Method

### Overall Architecture
EGO cleanly separates population-based evolutionary training from single-pass deployment. Given latent Gaussian noise and a task condition (such as target heavy-atom count or a molecular scaffold), a compact one-step generator predicts all node and edge logits in parallel in one forward pass and applies masked Gumbel-max hard sampling to decode a complete discrete graph. During training, antithetic rank-one parameter perturbations around the central weights are evaluated under **identical latent inputs, conditions, reference batches, and Gumbel sampling noise** on a composite hard-graph objective (multi-feature distribution matching, structural constraint penalties, and an optional history-dependent rarity reward). Shaped fitness differences form a search direction that updates the central parameters via Adam; once trained, only the central generator is kept so every proposal costs a single neural evaluation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Gaussian latent z + condition c<br/>(atom count n / molecular scaffold)"] --> B["One-Step Parallel Discrete Decoding<br/>single forward logits + masked hard sampling"]
    B --> C["Batch of complete hard discrete graphs"]
    C --> D["Hard-Graph Composite Objective<br/>Energy/Drift distribution match + structural penalties"]
    C --> E["History-Dependent Rarity Reward<br/>exploration weighted by fixed visit counts"]
    D --> F["Shared-Noise Antithetic Rank-One ES<br/>compare θ+ε vs θ-ε fitness and Adam update"]
    E --> F
    F -->|update central weights θ| B
    F -->|keep central network at deployment| G["Single-step inference for diverse candidate library"]
```

### Key Designs

**1. One-Step Parallel Discrete Decoding: emitting complete graphs in one forward pass with structural masks**

To eliminate the serial sampling bottleneck of diffusion and autoregressive models, EGO uses a compact multilayer perceptron (e.g., a 3-layer ReLU MLP of width 768 or 1,024) to predict all discrete output logits simultaneously, followed by deterministic structural masking and hard sampling. For unconditional molecular generation, the MLP takes a 96-dimensional Gaussian vector concatenated with a one-hot heavy-atom count and outputs atom-state logits and unordered atom-pair bond logits; adding independent standard Gumbel noise, taking argmax, symmetrizing bonds, and masking inactive positions guarantees the requested graph size, symmetry, and absence of self-loops. For scaffold completion, a dedicated one-step decoder preserves the input core atoms and bonds while predicting added atom types, parent attachments (chosen from the scaffold or earlier added atoms to guarantee attachment), and extra ring-closing edges. For NAS-Bench-101, an unconditional MLP predicts logits for the 21 strict upper-triangular edges of a 7-node DAG and operations for its 5 internal nodes, enforcing acyclicity by construction.

Keeping the decoder lightweight and pushing complex chemical or task feasibility into the training objective keeps deployment latency minimal while preserving full parallel throughput.

**2. Hard-Graph Composite Objective: surrogate-free distribution matching and structural penalties**

Because continuous relaxations misalign with hard discrete feasibility, EGO extracts domain features directly from every hard-decoded graph—including invalid graphs so they contribute corrective signal rather than vanishing from the objective. For molecules, seven feature families are computed: atom states, valence histograms, bond-type ratios, 1-hop and 2-hop bond-aware Weisfeiler-Lehman (WL1/WL2) neighborhood histograms, normalized-Laplacian eigenvalue spectra, and global bond/component/cycle statistics. After normalizing each family by the mean pairwise distance of the unperturbed batch, EGO measures discrepancy against a reference batch using empirical Energy distance:

$$\widehat{\mathcal{E}}_r = \frac{2}{BB_+}\sum_{i,j} d\bigl(f_i^{(r)}, h_j^{(r)}\bigr) - \frac{1}{B(B-1)}\sum_{i\neq i'} d\bigl(f_i^{(r)}, f_{i'}^{(r)}\bigr) - \frac{1}{B_+(B_+-1)}\sum_{j\neq j'} d\bigl(h_j^{(r)}, h_{j'}^{(r)}\bigr)$$

The first term pulls generated features toward the reference data, while the second explicitly rewards spread within the generated batch, providing an inherent anti-collapse diversity signal. Because the interface only consumes hard-sample scores, the distribution term is modular: scaffold completion swaps global Energy for Drift, a local attraction-repulsion objective. On top of distribution matching, molecular generation adds three hard structural penalties—mean atom valence error, a connectivity penalty combining multi-component indicator and non-largest-component fraction, and a local-chemistry penalty measuring $\ell_1$ distance to training bond-count patterns plus unsupported endpoint-bond combinations—steering probability mass directly into chemically valid regions without differentiable surrogates.

**3. History-Dependent Rarity Reward: countering finite-budget duplicate collapse**

Proposition 1 shows that for $N$ independent draws, expected distinct successful count satisfies $\mathbb{E}[U_N \mid c] \ge \max\{0, N\alpha_\theta(c) - \binom{N}{2}\Gamma_\theta(c)\}$, separating total success probability $\alpha_\theta(c)$ from the collision probability $\Gamma_\theta(c)$ that two independent samples hit the same successful identity. Raising validity alone therefore fails whenever probability mass concentrates on a small set of safe structures.

EGO counters this with a batch rarity reward applied only to feasible hard graphs (connected, zero valence error, and locally compliant), decayed by their historical visit counts:

$$\mathcal{R}_t = \frac{1}{B}\sum_{i=1}^{B}\frac{\mathbf{1}_{\mathrm{feasible}}(\widehat{G}_i)}{\sqrt{1 + \widehat{v}_t(h(\widehat{G}_i))}}$$

Visit counts are approximated via the minimum of two hash-bucket counters held fixed while scoring the current population, updated afterward using eligible graphs from the unperturbed batch, and halved (floor) every 1,000 updates so early counts do not permanently freeze exploration. Although it never checks training-set novelty directly, this term continuously spreads probability mass across under-visited valid structures.

**4. Shared-Noise Antithetic Rank-One ES: low-memory, low-jitter derivative-free updates**

When scoring perturbed discrete generators with independent Gumbel draws, resampling noise alone creates output disagreements even between identical parameters. EGO couples each antithetic pair $\theta_{m,\ell}^{\pm} = \theta_\ell \pm \sigma_\ell u_{m\ell} v_{m\ell}^{\top}$ with the exact same latent vectors, conditions, reference batch, and Gumbel noise. Lemma 1 bounds the per-site disagreement probability under shared noise by $\min\{1, e^{2\delta(\Delta)}-1\}$, which vanishes as the logit perturbation $\delta(\Delta)$ shrinks so discrete flips occur only near argmax boundaries.

Using rank-one outer products $u_{m\ell} v_{m\ell}^\top$ keeps population memory overhead small. Molecular runs apply centered rank shaping separately to base fitness and rarity (while NAS uses centered negative loss without rarity), combine antithetic differences into a search direction, and update the central network with Adam—absorbing all extra evaluations into training while keeping inference one-step.

### Loss & Training
The molecular base batch fitness is $F_{\mathrm{mol}} = -\sum_{r=1}^7 \widehat{\mathcal{E}}_r - 2\overline{C}_{\mathrm{val}} - 0.5\overline{C}_{\mathrm{conn}} - \overline{C}_{\mathrm{local}}$, with rarity added at weight $0.2$ after separate rank shaping. Main QM9, ZINC250K, and GuacaMol runs train for 120,000 updates with a population of $M=192$ perturbed networks, fitness batch size $B=96$, reference batch size $B_+=192$, and 96-dim latent noise. Scaffold completion uses the Drift objective with the scaffold-conditioned one-step decoder. NAS-Bench-101 trains for 15,000 updates with Energy discrepancy plus a fixed structural-violation penalty, without rarity or rank shaping.

## Key Experimental Results

### Main Results

The table below summarizes representative results across three settings: unconditional molecular generation (QM9 and ZINC250K vs. one-step flow map CFM-ECLD and multi-step diffusion DeFoG), matched-time scaffold completion (100 held-out queries, shared ~6.08 s generation+screening deadline per query), and NAS-Bench-101 (10,000 proposals counting distinct held-out top-10% elite architectures).

| Task / Dataset | Method | Steps | Primary Yield Metric | Efficiency / Fidelity |
|--------|------|------|----------|------|
| QM9 | EGO (Ours) | 1 | VU 78.21% (Valid 93.46%, Unique 83.69%) | $E_{\mathrm{VU}}$ 268,980 (~**52.8x** CFM-ECLD), FCD 3.53 |
| QM9 | CFM-ECLD | 1 | VU ~85.45% (Valid 95.8%, Unique 89.2%) | $E_{\mathrm{VU}}$ 5,096, FCD 2.16 |
| QM9 | DeFoG | 500 | VU ~95.72% (Valid 99.3%, Unique 96.3%) | $E_{\mathrm{VU}}$ 11.1, FCD 0.12 |
| ZINC250K | EGO (Ours) | 1 | VU 90.66% (Valid 94.02%, Unique 96.42%) | $E_{\mathrm{VU}}$ 71,781 (~**208x** CFM-ECLD), 2,525 VU/s, FCD 30.36 |
| ZINC250K | CFM-ECLD | 1 | VU ~93.03% (Valid 93.5%, Unique 99.5%) | $E_{\mathrm{VU}}$ 345, FCD 20.0 |
| ZINC250K | DeFoG | 500 | VU ~99.21% (Valid 99.22%, Unique 99.99%) | $E_{\mathrm{VU}}$ 0.730, FCD 1.425 |
| ZINC Scaffold (6.08 s) | EGO (Ours) | 1 | **547.3** passing/query (28.95% pass, 73/100 wins) | 1,892.7 screened/query; **44.3x** faster to SMILES at 100k |
| ZINC Scaffold (6.08 s) | MoLeR | AR | 54.5 passing/query (21.27% pass, 14/100 wins) | 256.0 screened/query; coverage 85/100 vs. EGO 79/100 |
| NAS-Bench-101 (10k) | EGO (Ours) | 1 | Held-out elite **2.22%** (221.7), VU **55.51%** | Mean test acc 91.85%, Feature MMD 27.70 ($\times 10^{-3}$) |
| NAS-Bench-101 (10k) | STE / Soft | 1 | Held-out elite 1.38% / 1.44%, VU 33.25% / 25.12% | Mean test acc 92.38% / **92.70%**, Feature MMD 10.90 / **3.10** |

### Ablation Study

Two controlled studies isolate the update recipe and rarity term: (1) full ZINC250K under a matched **30-minute active training budget** (same GPU and $3\times 768$ generator) comparing EGO, EGO0 (no rarity), STE, and Soft; (2) QM9 at a matched **11.52M hard-reward graph evaluations** (no rarity or rank shaping, identical hard reward) comparing EGO against RLOO.

| Study & Config | Full Valid (%) | Strict Valid (%) | Strict VUN (%) | Note |
|------|---------|---------|---------|------|
| ZINC250K 30min · EGO (full) | 86.94 ± 5.26 | 79.69 ± 8.47 | **77.91 ± 7.92** | 25.84k updates; **13.47x** Soft's yield |
| ZINC250K 30min · EGO0 (w/o rarity) | 71.53 ± 4.95 | 61.71 ± 3.58 | 53.73 ± 3.70 | 25.95k updates; -24.19 pp w/o rarity, still 9.29x Soft |
| ZINC250K 30min · STE | 79.12 ± 4.15 | 57.26 ± 11.27 | 29.50 ± 1.76 | 145.73k updates (5.64x updates), lags substantially |
| ZINC250K 30min · Soft | **92.82 ± 4.70** | 66.81 ± 25.46 | 5.78 ± 9.86 | 156.58k updates (6.06x), high validity but severe collapse |
| QM9 Matched Eval · EGO (no rarity/rank) | 76.71 ± 3.67 | 70.70 ± 2.59 | **38.39 ± 2.89** | 625 updates; beats RLOO on all 5 seeds (+26.34 pp) |
| QM9 Matched Eval · RLOO | **98.64 ± 0.86** | **97.77 ± 1.04** | 12.05 ± 0.53 | 120,000 updates; high validity & lower FCD (4.16 vs 5.25), heavy repeats |

### Key Findings
- **Both the ES update recipe and the rarity reward drive large gains**: In the 30-minute ZINC250K control, removing rarity (EGO0, 53.73% Strict VUN) still strongly outperforms STE (29.50%) and Soft (5.78%) despite the gradient baselines completing roughly 6x more updates; adding rarity contributes another +24.19 percentage points to reach 77.91%.
- **High validity can mask severe duplicate collapse**: Soft on ZINC250K (92.82% full validity, 5.78% Strict VUN) and RLOO on QM9 (97.77% strict validity, 12.05% Strict VUN) directly illustrate Proposition 1—gradient/policy baselines frequently concentrate probability mass on a narrow set of valid outputs, whereas EGO spreads mass across distinct structures.
- **Clear efficiency-fidelity trade-off and task boundary**: EGO sits at the low end of training cost (0.30 h QM9, 2.10 h ZINC250K, 14.85 h GuacaMol) and achieves 50x-200x higher estimated VU efficiency than CFM-ECLD, but incurs noticeably worse FCD (e.g., 30.36 vs. 20.0 for CFM-ECLD and 1.425 for DeFoG on ZINC250K). On binarized MNIST—where every binary array is trivially valid—Soft outperforms EGO in LeNet Frechet distance (420.6 vs. 599.8) and predicted digit coverage (8.33/10 vs. 6.33/10), confirming that EGO's advantage is specific to constrained discrete spaces where differentiable surrogates distort hard feasibility and diversity.

## Highlights & Insights
- **Finite-budget distinct yield formulation (Proposition 1)**: Decomposing expected distinct hits into success mass $\alpha_\theta$ and collision probability $\Gamma_\theta$ cleanly exposes why validity and conditional uniqueness alone misrepresent practical candidate-library utility.
- **Theoretically grounded shared-noise antithetic coupling**: Bounding per-site categorical flip probability by $e^{2\delta(\Delta)}-1$ removes resampling jitter from discrete evolutionary comparisons; this noise-coupling trick is readily transferable to other discrete black-box optimization or prompt/program search problems.
- **Training compute traded for one-step screening throughput**: In scaffold completion, a 44.3x speedup to SMILES translates into 10.05x more filter-passing candidates within the same wall-clock budget, demonstrating how fast proposal generation can outweigh modest per-sample quality gaps in screening pipelines.
- **Transparent negative control**: Reporting binarized MNIST where Soft beats EGO establishes an honest empirical boundary between hard-constrained combinatorial design and unconstrained discrete distribution matching.

## Limitations & Future Work
- **Distributional fidelity and conditional coverage gaps**: FCD trails multi-step diffusion and flow-map models on molecular benchmarks, scaffold query coverage (79/100) trails MoLeR (85/100), and NAS-Bench-101 mean accuracy and feature MMD trail Soft.
- **Dependence on hand-crafted features and rule penalties**: Energy/Drift quality hinges on the chosen domain descriptors (seven graph feature families) and explicit structural penalties; matching finite feature summaries does not guarantee full distributional alignment and requires domain engineering for new tasks.
- **Scalability to larger generators and graphs remains open**: All experiments use compact MLPs (million-parameter scale) with $O(n^2)$ edge predictions; how population-based ES scales to much larger graphs or Transformer backbones is not yet established.
- **Heuristic downstream screening**: Molecular screening relies on QED, SA, and PAINS rules rather than docking or wet-lab assays; pairing EGO as a high-throughput proposal generator with a downstream reranker or iterative refiner is a promising next step.

## Related Work & Insights
- **vs CFM-ECLD / CFM-CSD (one-step flow maps)**: CFM distills multi-step flows into one step and preserves better FCD, but requires heavy training time and much larger dense inference FLOPs; EGO trains compact MLPs directly on hard outputs for 50x-200x higher estimated VU efficiency at the cost of higher FCD.
- **vs DeFoG / Cometh / DiGress (multi-step discrete diffusion/flow)**: Iterative models dominate FCD and absolute validity using 50-1,000 steps, making them better suited when distributional fidelity matters more than proposal throughput; EGO targets rapid bulk library generation.
- **vs MoLeR (motif-based autoregressive scaffold completion)**: MoLeR achieves broader query coverage and higher top-QED hits more often, whereas EGO delivers a 44.3x generation speedup and 10.05x more filter-passing completions under matched time budgets.
- **vs Soft / STE / RLOO (gradient-based discrete training)**: EGO substantially outperforms relaxation and score-function baselines on distinct candidate yield under hard structural constraints, while continuous relaxation remains preferable on unconstrained discrete image modeling (binarized MNIST).

## Rating
- Novelty: ⭐⭐⭐⭐ Combines a clean finite-budget distinct yield formulation with shared-noise low-rank ES to provide a practical surrogate-free training interface for one-step discrete generators.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers three molecular benchmarks, matched-time scaffold screening, NAS-Bench-101, a binarized MNIST negative control, and matched-time / matched-evaluation ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing, rigorous theoretical motivation, and unusually candid reporting of trade-offs, protocol caveats, and failure regimes.
- Value: ⭐⭐⭐⭐ Offers a highly cost-effective one-step proposal paradigm for high-throughput molecular screening and constrained discrete design.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] Scalable Equilibrium Sampling with Sequential Boltzmann Generators](../../ICML2025/computational_biology/scalable_equilibrium_sampling_with_sequential_boltzmann_generators.md)
- [\[NeurIPS 2025\] One Small Step with Fingerprints, One Giant Leap for De Novo Molecule Generation from Mass Spectra](../../NeurIPS2025/computational_biology/one_small_step_with_fingerprints_one_giant_leap_for_de_novo_molecule_generation_.md)
- [\[NeurIPS 2025\] Split Gibbs Discrete Diffusion Posterior Sampling](../../NeurIPS2025/computational_biology/split_gibbs_discrete_diffusion_posterior_sampling.md)
- [\[ICLR 2026\] Ultra-Fast Language Generation via Discrete Diffusion Divergence Instruct](../../ICLR2026/computational_biology/ultra-fast_language_generation_via_discrete_diffusion_divergence_instruct.md)
- [\[ICLR 2026\] CryoNet.Refine: A One-step Diffusion Model for Rapid Refinement of Structural Models with Cryo-EM Density Map Restraints](../../ICLR2026/computational_biology/cryonetrefine_a_one-step_diffusion_model_for_rapid_refinement_of_structural_mode.md)

</div>

<!-- RELATED:END -->

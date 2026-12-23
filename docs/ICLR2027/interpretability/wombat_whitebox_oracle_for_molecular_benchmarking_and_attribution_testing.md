---
title: >-
  [Paper Note] WOMBAT: Whitebox Oracle for Molecular Benchmarking and Attribution Testing
description: >-
  [ICLR 2027][Interpretability][GNN Explainability] WOMBAT introduces 14 hand-crafted whitebox MPNNs validated on millions of PubChem molecules to provide exact attribution ground truth and diagnose post-hoc GNN explainer failure modes.
tags:
  - ICLR 2027
  - Interpretability
  - GNN Explainability
  - Whitebox Oracle
  - Molecular Attribution
date: 2026-12-19
content_hash: c52c434af5e19389
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/wombat_whitebox_oracle_for_molecular_benchmarking_and_attribution_testing/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/wombat_whitebox_oracle_for_molecular_benchmarking_and_attribution_testing/) for clean math rendering, diagrams, and cross-venue search.

# WOMBAT: Whitebox Oracle for Molecular Benchmarking and Attribution Testing

**Conference**: ICLR 2027  
**arXiv**: [2610.00713](https://arxiv.org/abs/2610.00713)  
**OpenReview**: [https://openreview.net/forum?id=fPyMZ3IrSf](https://openreview.net/forum?id=fPyMZ3IrSf)  
**Code**: [https://github.com/gmum/wombat/](https://github.com/gmum/wombat/)  
**Area**: Interpretability  
**Keywords**: GNN Explainability, Whitebox Oracle, Molecular Attribution, Integrated Gradients, PGExplainer  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/wombat_whitebox_oracle_for_molecular_benchmarking_and_attribution_testing/](https://en.papernotes.org/ICLR2027/interpretability/wombat_whitebox_oracle_for_molecular_benchmarking_and_attribution_testing/)  

## TL;DR
WOMBAT introduces 14 hand-crafted whitebox message-passing neural networks (MPNNs) empirically validated at 100% accuracy across millions of real PubChem molecules to detect acyclic SMARTS motifs, eliminating model-explainer ambiguity to isolate and amplify concrete failure modes in Integrated Gradients, PGExplainer, and other post-hoc GNN explainers.

## Background & Motivation
Graph Neural Networks (GNNs) underpin modern cheminformatics across property prediction, virtual screening, and therapeutic design, making post-hoc explainability (XAI) methods such as GNNExplainer, PGExplainer, and Integrated Gradients essential for verifying that models rely on genuine chemistry rather than spurious shortcuts. Yet evaluating whether an explainer is trustworthy on real molecules remains fundamentally blocked by the lack of attribution ground truth. Benchmarks that treat task-defined motifs as ground truth (e.g., MUTAG, Benzene, B-XAIC) still evaluate trained black-box models, so an unexpected attribution cannot distinguish explainer failure from shortcut learning; meanwhile, perturbation-based metrics such as Fidelity risk probing models on out-of-distribution inputs.

The True-to-the-model (Tttm) benchmark initiated an axiomatic shift by auditing explainers against whitebox classifiers with hard-coded decision logic, removing model-side ambiguity. However, Tttm is restricted to abstract node classification on synthetic graphs and lacks the structural richness and valence constraints of real chemistry. Conversely, chemically realistic benchmarks like B-XAIC provide large-scale molecular datasets and negative-explanation checks, but cannot guarantee that their trained black-box models actually implement the intended motif rules. Bridging axiomatic whitebox rigor with real-world molecular graphs remains an open gap.

This paper turns standard message passing into a manually parameterized logical circuit whose exact decision rule is known by construction and empirically verifiable across millions of real molecules. **Core idea: hand-craft 14 whitebox MPNNs with gated message passing and a continuous De Morgan graph readout to detect acyclic SMARTS motifs with zero validation errors on PubChem, turning their exact matching subgraphs into true-to-the-model attribution ground truth for benchmarking and mechanistic failure-mode diagnosis.**

## Method

### Overall Architecture
WOMBAT follows a four-stage pipeline from chemical oracle construction to mechanistic XAI diagnosis. It first selects 14 acyclic SMARTS patterns from a biologically enriched motif library and filters PubChem to assemble large-scale validation sets containing random and Tversky hard negatives. It then encodes each motif detector as a hand-weighted logical-circuit MPNN with zero-baseline masking semantics, paired with two graph-level readouts ($r_1$ and $r_2$). Finally, it evaluates seven post-hoc explainers under a dual positive/negative protocol and constructs functionally equivalent adversarial whiteboxes to isolate and reproduce exact mathematical causes of attribution failure.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["PubChem Molecules &<br/>4,860 KRFP SMARTS"] --> B["Chemical Motif Selection and<br/>Tversky Hard-Negative Construction"]
    B --> C["Logical-Circuit Whitebox MPNN and<br/>Zero-Baseline Masking Semantics"]
    C --> D["Continuous De Morgan Graph Readout<br/>(r1 and r2)"]
    D --> E["Dual-Track Attribution Evaluation and<br/>Adversarial Whitebox Diagnostics"]
    E --> F["Explainer Failure Modes &<br/>Diagnostic Benchmark"]
```

### Key Designs

**1. Chemical Motif Selection and Tversky Hard-Negative Construction: aligning SMARTS motifs with MPNN expressivity and challenging local mimics**

Because standard MPNNs cannot generally detect arbitrary cyclic substructures, the authors select 14 acyclic motifs of varying sizes (up to 7 MPNN layers for Pattern 3) from the 1,655 acyclic entries (34.1%) in the 4,860-pattern Klekota-Roth (KRFP) library, while allowing input molecules themselves to contain arbitrary rings. To match standard message-passing mechanics, strict neighbor uniqueness for wildcard atoms is relaxed (and `[NH]` is relaxed to `[N;H1,H2]` in Patterns 3 and 5). Across 99,126 molecules, original and relaxed SMARTS disagree on only 0.91% overall, with higher disagreement concentrated in Patterns 2 (74.19%), 5 (29.41%), and 6 (5.91%). Ground-truth attributions label the union of all matched motif occurrences as 1 (including neighbors required by wildcard or degree constraints) and all remaining atoms as 0.

To validate each whitebox thoroughly, all PubChem SMILES are filtered for RDKit parsability and maximum valence limits (C ≤ 4, N ≤ 4, O ≤ 2, S ≤ 6). For each motif, up to 5 million positives, 5 million random negatives, and 5 million hard negatives are sampled. Hard negatives are molecules lacking the motif yet sharing at least half of the pattern's active ECFP4 fingerprint bits (Tversky index $\ge 0.5$ with $\alpha=1, \beta=0$), directly targeting near-miss structures that mimic fragments of the target motif.

**2. Logical-Circuit Whitebox MPNN and Zero-Baseline Masking Semantics: compiling chemical predicates into exact message passing**

Every non-hydrogen atom is represented by a 110-dimensional vector concatenating a 100-dimensional atomic-number one-hot encoding and a 10-dimensional attached-hydrogen-count one-hot encoding; each bond is a 4-dimensional bond-type one-hot vector (single, double, triple, aromatic). Given hand-specified weight matrices $W_{\mathrm{from}}, W_{\mathrm{to}}, W_e$ and bias vector $b$, messages and node updates are computed as:

$$m_{ij} = \mathrm{ReLU}(x_i^T W_{\mathrm{from}}) \odot \mathrm{ReLU}(x_j^T W_{\mathrm{to}}) \odot \mathrm{ReLU}(e_{ij}^T W_e)$$

$$z_i = \mathrm{ReLU}\!\left(b + \sum_{v_j \in \mathcal{N}(v_i)} m_{ji}\right)$$

Element-wise multiplicative gating combined with negative biases implements neighbor-counting predicates of the form "a node with feature $X$ connected via bond type $Z$ to at least $N$ nodes with feature $Y$." When variable valences could inflate summed messages (such as 3- vs. 4-carbon nitrogens in Pattern 4), the circuit splits into mutually exclusive pathways to prevent false positives. Crucially, none of the 14 main whiteboxes use positive biases, so setting a node's feature vector to zero prevents it from sending or receiving any messages, making zero-feature masking mathematically identical to node deletion. This guarantees a valid zero baseline ($f(0)=0$) for path-integral methods like Integrated Gradients.

**3. Continuous De Morgan Graph Readout ($r_1$ and $r_2$): removing max-pooling gradient bias and linking AUROC to Fidelity**

After the final MPNN layer, the readout signals motif presence if and only if at least one node has all $d$ output features strictly positive. Alongside a simple max-pooling readout $r_1 = \max_{v_i \in V}\left(\prod_{j=1}^d \mathrm{ReLU}(x_{i,j})\right)$, WOMBAT introduces a continuous De Morgan readout $r_2$:

$$r_2 = \mathrm{ReLU}\!\left(1 - \prod_{v_i \in V} \mathrm{ReLU}\!\left(1 - \prod_{j=1}^d \mathrm{ReLU}(x_{i,j})\right)\right)$$

The inner product implements a logical AND over node features, while the outer expression applies De Morgan's law to realize a global OR without $\max$ pooling. Unlike $r_1$, which is unbounded and routes gradients to only a single motif instance when multiple occurrences exist, $r_2$ produces exact binary outputs $\{0, 1\}$ on unscaled one-hot inputs. In Appendix C, the authors prove that under $r_2$, the ground-truth union $G_{\mathrm{GT}}$ simultaneously maximizes $\mathrm{Fidelity}^{+\mathrm{prob}}$ (to 1) and minimizes $\mathrm{Fidelity}^{-\mathrm{prob}}$ (to 0), and that achieving $\mathrm{AUROC}=1$ guarantees the existence of a thresholded subgraph attaining optimal fidelity (and optimal sparsity in single-motif graphs).

**4. Dual-Track Attribution Evaluation and Adversarial Whitebox Diagnostics: moving from leaderboard scores to mechanistic root-cause analysis**

For XAI evaluation, up to 10,000 positive and 10,000 stratified negative molecules (up to 5,000 Tversky hard negatives plus random negatives) are sampled per motif. Positive molecules are scored by macro-averaged per-molecule node AUROC and Average Precision (AP), excluding molecules composed entirely of the motif. Negative molecules are evaluated by the interquartile-range (IQR) uniformity test from B-XAIC, succeeding only when no node attribution lies outside $[Q_1 - 1.5\cdot\mathrm{IQR}, Q_3 + 1.5\cdot\mathrm{IQR}]$. Edge-only explainers (PGExplainer) are mapped to node scores by summing incident edge attributions.

Because whitebox implementations for a motif are non-unique, WOMBAT leverages equivalent rewrites as controlled diagnostic probes. For Pattern 12, the authors build four whiteboxes with identical $r_2$ decision functions: the original 1-layer model, a 2-layer pro-PGExplainer variant, a 3-layer anti-PGExplainer variant that shifts activation onto adjacent atoms, and a 6-layer anti-IG variant that propagates redundant neighbor activations $C_i$ to induce gradient leakage along interpolation paths. They also build an idiomatic PyG `GINEConv` whitebox detecting co-occurring fluorine and carbonyl groups to test transferability beyond WOMBAT's custom MPNN.

## Key Experimental Results

### Main Results
All 14 whiteboxes achieve 100% classification accuracy (zero false positives and zero false negatives at threshold 0.5) on their PubChem validation sets, each tested against strictly more than 5 million negative molecules. The table below summarizes seven post-hoc explainers across all 14 motifs (from Tables 2, S7, and S8):

| Explainer | Mean AUROC ($r_1$) | Mean AUROC ($r_2$) | Mean AP ($r_1$) | Mean AP ($r_2$) | Perfect Motifs ($r_1$ / $r_2$) | Neg. IQR Failures |
|-----------|--------------------|--------------------|-----------------|-----------------|--------------------------------|-------------------|
| GNNExplainer | 0.534 | 0.536 | 0.402 | 0.404 | 0/14 / 1/14 | 0 / 140,000 |
| PGExplainer | 0.536 | 0.536 | 0.404 | 0.404 | 0/14 / 0/14 | 1 / 140,000 |
| Input × Gradient | 0.971 | 0.500 | 0.962 | 0.343 | 1/14 / 0/14 | 0 / 140,000 |
| Saliency | 0.972 | 0.500 | 0.963 | 0.343 | 1/14 / 0/14 | 0 / 140,000 |
| SubgraphX | 0.899 | 0.894 | 0.816 | 0.812 | 0/14 / 0/14 | N/A |
| SHAP Sampling (SVS) | 0.987 | 0.989 | 0.989 | 0.989 | 2/14 / 2/14 | 0 / 140,000 |
| Integrated Gradients (IG) | 0.971 | **0.999** | 0.962 | **0.999** | 1/14 / **11/14** | 0 / 140,000 |

Note: the random AP baseline mean is 0.343; SHAP Sampling and SubgraphX are evaluated on up to 100 molecules per class due to computational cost. "Perfect Motifs" counts motifs where every positive molecule achieved $\mathrm{AUROC}=1.0$.

### Ablation Study
The table below summarizes the controlled diagnostic experiments on functionally equivalent Pattern 12 whiteboxes (under $r_2$) and the standard `GINEConv` whitebox (fluorine + carbonyl task, Table S2):

| Config / Whitebox Variant | Explainer | Mean AUROC | Perfect Rate ($\mathrm{AUROC}=1$) | Key Observation |
|---------------------------|-----------|------------|-----------------------------------|-----------------|
| Pattern 12 Original (1-layer) | IG | 1.000 | 100.00% (9,999/9,999) | Flawless ranking on standard implementation |
| Pattern 12 anti-IG (6-layer redundant) | IG | 0.970 | **7.60%** | Identical $r_2$ rule, yet redundant $C_i$ paths smear attribution |
| Pattern 12 Original (1-layer) | PGExplainer | 1.000 | <100% (2 pos, 1 neg fail) | Learns $A1 \Rightarrow B1$ shortcut, misattributing formyl anions |
| Pattern 12 pro-PGExplainer (2-layer) | PGExplainer | 1.000 | **100.00%** | Consolidating into single feature $A2$ eliminates shortcut |
| Pattern 12 anti-PGExplainer (3-layer) | PGExplainer | 0.983 | **5.00%** | Spreading activation to neighbors creates final-layer ambiguity |
| GINEConv Whitebox (F + C=O) | Saliency | 0.7884 | 0.03% (3/9,999) | Only method with any perfect cases, via accidental O gradients |
| GINEConv Whitebox (F + C=O) | IG / Input×Grad | 0.7077 | 0.00% (0/9,999) | Misses topologically relied atoms (zero-embedded O, F neighbor) |
| GINEConv Whitebox (F + C=O) | GNNExplainer | 0.7075 | 0.00% (0/9,999) | Credits only F and carbonyl C, omitting bonded motif neighbors |
| GINEConv Whitebox (F + C=O) | PGExplainer | 0.5000 | 0.00% (0/9,999) | Collapses to null attributions (1.0000 IQR is trivial) |

### Key Findings
- **Readout geometry flips local-gradient explainers**: Saliency and Input × Gradient score ~0.971 AUROC under $r_1$ but collapse completely to 0.500 under $r_2$ due to vanishing local gradients (violating the sensitivity axiom), whereas path-integrated IG improves from 0.971 to 0.999.
- **Transient interpolation gradients cause IG unfaithfulness**: Even under $r_2$, IG fails on Pattern 1 (7,621/7,660 perfect), Pattern 4 (964/1,137, ~15% failure rate), and Pattern 5 (29/31). Weight tracing reveals that non-motif neighbors do not alter the $r_2$ prediction, yet near the decision threshold ($\alpha \approx 0.96\text{--}0.98$) they boost internal neighbor-counting activations and generate transient positive gradients that accumulate along the path—an artifact amplified to 92.4% imperfection in the 6-layer anti-IG whitebox.
- **Structural and optimization bottlenecks break PGExplainer and GNNExplainer**: PGExplainer predicts edge importance from final-layer endpoint embeddings $[z_i; z_j]$, but in WOMBAT most nodes (including many motif nodes) have zero final activation, making motif edges and irrelevant edges indistinguishable ($[0;0]$). Even on Pattern 12, PGExplainer's MLP learns an $A1 \Rightarrow B1$ heuristic that fails on formyl anions. Both methods also suffer severe optimization fragility on Pattern 14: PGExplainer converged in only 1 of 7 runs at its best grid-search hyperparameters, and GNNExplainer succeeded in 0 of 50,000 random configurations (replacing products with $\min$ did not help).
- **Shapley Value Sampling degrades with motif size**: SVS achieves 100% perfection on small motifs (Patterns 12 and 14) but drops to 14% (3/22) on the largest motif (Pattern 3) at 100 samples, requiring larger sampling budgets to recover exact rankings.
- **Standard GINEConv exposes topological attribution blind spots**: On the disconnected F-* and C=O task, feature-based explainers consistently fail to credit atoms relied on purely through graph topology (fluorine's neighbor and zero-embedded oxygen). Moreover, negative molecules containing one of the two motifs genuinely raise logits, showing that IQR uniformity failure does not necessarily signal explainer error.

## Highlights & Insights
- **Decoupling model shortcuts from explainer errors on real chemistry**: Compiling SMARTS motifs into hand-weighted MPNNs verified on millions of PubChem molecules lets researchers trace even 0.01% attribution discrepancies directly to specific message-passing equations rather than guessing whether the model learned a shortcut.
- **Mechanistic loop from rare failure to adversarial stress test**: Rather than merely reporting high average AUROC for IG, the authors dissect the $\alpha \approx 0.98$ gradient spike in Patterns 4 and 5 and synthesize an equivalent 6-layer anti-IG whitebox that slashes IG's perfection rate from 100% to 7.60%—a clean blueprint for diagnostic XAI research.
- **Reusable whitebox engineering primitives**: The continuous De Morgan readout $r_2$ avoids max-pooling gradient starvation while linking $\mathrm{AUROC}=1$ to optimal fidelity, and non-positive biases enforce exact zero-baseline node-deletion semantics; both ideas transfer cleanly to auditing explainers on causal, temporal, or heterogeneous graphs.

## Limitations & Future Work
- **Acyclic motif scope and custom MPNN architecture**: Restricting to acyclic patterns excludes aromatic rings and heterocycles central to medicinal chemistry (as well as alcohols, primary amines, nitriles, and ureas). Furthermore, the main suite uses a custom multiplicatively gated MPNN, leaving open how frequently these exact failure modes arise in standard trained GNNs (e.g., GCN, GAT, Graph Transformers).
- **Empirical rather than formal verification and ranking-only metrics**: Whitebox correctness is validated empirically on millions of molecules rather than formally proved (e.g., in Lean). As noted in Appendix C.3, AUROC only verifies that an ideal separation threshold exists, without measuring attribution calibration or threshold selection in real downstream use.
- **Concrete next steps**: Extend whitebox oracles to cyclic motifs using cycle-aware GNNs or explicit ring features; use WOMBAT as a unit-test suite to evaluate adaptive path methods (such as Guided IG) and topology-masking explainers; and measure the prevalence of redundant-message and zero-activation bottlenecks in naturally trained molecular GNNs.

## Related Work & Insights
- **vs B-XAIC (Proszewska et al., 2025)**: B-XAIC offers 50,000 real molecules across 7 tasks with negative-explanation IQR evaluation, but still relies on trained black-box GNNs that preserve model-explainer ambiguity. WOMBAT adopts its negative-evaluation protocol while replacing trained models with exact whitebox oracles across 14 tasks and millions of validation molecules.
- **vs Tttm (Monti et al., 2024; Nerini et al., 2025)**: Tttm pioneered whitebox true-to-the-model auditing for GNN explainers, but only on abstract synthetic node-classification graphs. WOMBAT brings this axiomatic rigor to graph-level classification on real PubChem molecules with SMARTS-grounded chemical motifs and Tversky hard negatives.
- **vs MUTAG / Benzene / Fluoride-Carbonyl**: Early molecular XAI benchmarks are small, single-task or few-task, and confounded by trained black-box models. Beyond scaling to 14 verified oracles, WOMBAT adapts the Fluoride-Carbonyl task into a `GINEConv` whitebox, exposing how disconnected motifs and topological zero-embedding nodes break all tested feature explainers.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First benchmark uniting hand-crafted whitebox MPNN logical circuits with millions of real PubChem molecules for mechanistic GNN attribution diagnosis.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thoroughly validates 14 motifs on >5M negatives each, benchmarks 7 explainers across two readouts, and adds equivalent-rewrite and GINEConv stress tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined, and candid about scope—explicitly avoiding overclaiming prevalence in idiomatic GNNs while providing crisp mathematical failure traces.
- Value: ⭐⭐⭐⭐⭐ Open-sourced whitebox weights, datasets, and evaluation code form a high-signal diagnostic testbed for building next-generation graph explainers.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Interaction-Aware Influence Functions for Group Attribution](interaction-aware_influence_functions_for_group_attribution.md)
- [\[ICML 2025\] Foundation Molecular Grammar: Multi-Modal Foundation Models Induce Interpretable Molecular Grammar](../../ICML2025/interpretability/foundation_molecular_grammar_multi-modal_foundation_models_induce_interpretable_.md)
- [\[ICLR 2027\] Matryoshka attribution: Learning to attribute language model outputs to representations and weights](matryoshka_attribution_learning_to_attribute_language_model_outputs_to_represent.md)
- [\[ICLR 2027\] dattri-LLM: A Unified and Efficient Library for Training Data Attribution at LLM Scale](dattri-llm_a_unified_and_efficient_library_for_training_data_attribution_at_llm_.md)
- [\[ICLR 2026\] SEED-SET: Scalable Evolving Experimental Design for System-level Ethical Testing](../../ICLR2026/interpretability/seed-set_scalable_evolving_experimental_design_for_system-level_ethical_testing.md)

</div>

<!-- RELATED:END -->

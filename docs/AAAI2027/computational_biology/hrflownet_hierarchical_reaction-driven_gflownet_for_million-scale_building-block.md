---
title: >-
  [Paper Note] HRFlowNet: Hierarchical Reaction-Driven GFlowNet for Million-Scale Building-Block Libraries
description: >-
  [AAAI 2027 (acceptance self-reported by the authors)][Computational Biology][reaction-driven molecular generation] HRFlowNet combines a reaction-role-aware two-stage building-block hierarchy, a three-level factorized forward policy, and a reaction-depth-discounted reward to run full-library molecular generation over 1.49M building blocks and 71 reaction templates without random subsampling, improving macro-averaged Vina docking scores over RxnFlow by 0.66 kcal/mol across five…
tags:
  - "AAAI 2027 (acceptance self-reported by the authors)"
  - "Computational Biology"
  - "reaction-driven molecular generation"
  - "GFlowNet"
  - "hierarchical policy"
  - "million-scale building blocks"
  - "retrosynthetic recoverability"
content_hash: add718282ce1f8fc
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/computational_biology/hrflownet_hierarchical_reaction-driven_gflownet_for_million-scale_building-block/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/computational_biology/hrflownet_hierarchical_reaction-driven_gflownet_for_million-scale_building-block/) for clean math rendering, diagrams, and cross-venue search.

# HRFlowNet: Hierarchical Reaction-Driven GFlowNet for Million-Scale Building-Block Libraries

**Conference**: AAAI 2027 (acceptance self-reported by the authors)  
**arXiv**: [2612.10833](https://arxiv.org/abs/2612.10833)  
**Code**: [https://github.com/KaiZhao-bjut/HRFlowNet](https://github.com/KaiZhao-bjut/HRFlowNet)  
**Area**: Computational Biology  
**Keywords**: reaction-driven molecular generation, GFlowNet, hierarchical policy, million-scale building blocks, retrosynthetic recoverability  
**Web**: [https://en.papernotes.org/AAAI2027/computational_biology/hrflownet_hierarchical_reaction-driven_gflownet_for_million-scale_building-block/](https://en.papernotes.org/AAAI2027/computational_biology/hrflownet_hierarchical_reaction-driven_gflownet_for_million-scale_building-block/)  

## TL;DR

HRFlowNet combines a reaction-role-aware two-stage building-block hierarchy, a three-level factorized forward policy, and a reaction-depth-discounted reward to run full-library molecular generation over 1.49M building blocks and 71 reaction templates without random subsampling, improving macro-averaged Vina docking scores over RxnFlow by 0.66 kcal/mol across five Uni-Dock targets while maintaining comparable AiZynthFinder planning success (67.5% vs. 63.2%).

## Background & Motivation

Deep generative models can design high-scoring candidate molecules beyond fixed screening libraries, yet strong computational scores do not guarantee practical synthesizability. Heuristic proxies such as SA score, SCScore, and DFRscore neither provide explicit synthesis routes nor fully reflect chemical constraints. Reaction-driven generators (e.g., SynFlowNet, RGFN, RxnFlow) instead assemble molecules step by step from predefined reaction templates and purchasable building blocks (BBs), yielding explicit forward routes and far higher retrosynthetic recoverability than fragment-level generators such as FragGFN.

Scaling reaction-driven GFlowNets to million-scale BB catalogs (nearly 1.5M Enamine building blocks) creates an enormous flat action space, especially when bimolecular reactions must select a compatible second reactant. Prior full-library work such as RxnFlow mitigates this by randomly subsampling candidate actions at each update, so each step only inspects a small subset of the catalog. In addition, because the number of reachable terminal molecules grows rapidly with reaction depth, flow-matching GFlowNets naturally concentrate probability mass on longer reaction trajectories even when shorter routes achieve similar property scores, degrading retrosynthetic recoverability.

**Core idea: organize a million-scale BB library offline by reaction-template SMARTS roles and role-specific feature clusters so a three-level policy (reaction -> cluster -> leaf) can score the entire library without subsampling, paired with an exponential reaction-depth reward discount to discourage unnecessarily long routes.**

## Method

### Overall Architecture

HRFlowNet separates offline library organization from online hierarchical generation. Offline, it parses all reaction templates into unique reactant SMARTS roles, assigns all matching Enamine BBs to role sets, and recursively partitions each role set via bisecting k-means over molecular fingerprints and descriptors. Online, a Graph Transformer encodes the current intermediate molecule, and a three-level masked-softmax policy sequentially selects a reaction action, a complementary-role cluster, and a leaf action (a BB for the bimolecular reaction, a unimolecular reaction, or termination), trained end to end with the Trajectory Balance (TB) objective under a reaction-depth-discounted multi-objective reward.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["1.49M Enamine BBs +<br/>71 Reaction Templates"] --> B["Role-Aware Two-Stage BB Organization<br/>SMARTS role bucketing -> bisecting k-means"]
    B --> C["Graph Transformer Encodes<br/>Current Intermediate"]
    C --> D["Three-Level Factorized Forward Policy<br/>Reaction -> Role Cluster -> Leaf Action"]
    D -->|Continue reaction ℓ < Lmax| C
    D -->|Leaf terminates trajectory| E["Reaction-Depth-Aware Reward<br/>Discount by γ_step^ℓ(τ) + TB Training"]
```

### Key Designs

**1. Role-Aware Two-Stage BB Organization: compressing per-step scoring without truncating the catalog**

Flat scoring over a compatible role set $\mathcal{B}_\rho$ costs $O(|\mathcal{B}_\rho|)$ per step, while random subsampling discards valid candidates. HRFlowNet parses the 71 reaction templates (58 bimolecular, 13 unimolecular) with RDKit, reserializes reactant queries into canonical SMARTS, and merges identical queries into 104 unique reaction roles $\rho$. After filtering the Enamine catalog to 1,491,685 valid BBs matching at least one role, each BB is assigned via substructure matching to every role set $\mathcal{B}_\rho$ it satisfies (allowing overlap across roles).

Each retained BB is then represented by a unified 1,202-dimensional vector combining a 1,024-bit radius-2 Morgan fingerprint, a 167-bit MACCS fingerprint, and 11 library-standardized RDKit physicochemical descriptors. Within each role set, recursive bisecting k-means splits any cluster larger than $K_{\max}=1500$, producing 10,042 role-specific leaf clusters. At decision time, the policy scores only the role's cluster set $\mathcal{C}_\rho$ and at most $K_{\max}$ BBs inside the chosen cluster, reducing per-step cost from $O(|\mathcal{B}_\rho|)$ to $O(|\mathcal{C}_\rho| + K_{\max})$ while keeping 100% of compatible BBs reachable.

**2. Three-Level Factorized Forward Policy: FiLM query conditioning and unified leaf competition**

At a non-source state $s_t = (m_t, \ell_t)$, a Graph Transformer encodes the current molecule $m_t$ into an initial query, while reaction actions, role clusters, and individual BBs are embedded via reactant-product SMARTS encodings, mean cluster features, and BB features, respectively. Whenever applicable bimolecular reactions exist, the policy makes three sequential masked-softmax decisions—selecting a bimolecular reaction action $r_t$, a complementary-role cluster $c_t$, and a leaf action $z_t$—conditioning each next-level query through an MLP and FiLM layer:

$$P_F(a_t \mid s_t) = \pi_\theta^{\text{rxn}}(r_t \mid m_t) \cdot \pi_\theta^{\text{cluster}}(c_t \mid m_t, r_t) \cdot \pi_\theta^{\text{leaf}}(z_t \mid m_t, r_t, c_t)$$

Crucially, unimolecular reactions $U(s_t)$ and the termination action $a_{\text{stop}}$ are placed directly in the same leaf-level candidate set as the selected cluster's BBs $\mathcal{B}_{c_t}$ (with $a_{\text{stop}}$ masked at $\ell_t=0$ to require at least one reaction, and the first two levels skipped when no bimolecular reaction applies). Putting unimolecular reactions and termination alongside specific BB leaves prevents them from being overwhelmed by the massive number of bimolecular branches. From the empty source state $s_\emptyset$, the policy selects an initial cluster from the disjoint union of role clusters and then an initial BB, preserving its role identity for the first reaction.

**3. Reaction-Depth-Aware Reward: countering deep-branch flow accumulation with exponential discounting**

Because deeper reaction trees contain exponentially more terminal states, exact flow matching naturally allocates more forward probability mass to continuation branches even when shorter routes reach equally good molecules. Fixed-depth analysis confirms that longer reaction chains suffer steeply lower AiZynthFinder planning success. Treating the executed reaction count $\ell(\tau)$ as a coarse proxy for route complexity, HRFlowNet discounts the base property reward exponentially by reaction depth:

$$R_\gamma(\tau) = R_{\text{base}}(m(\tau)) \, \gamma_{\text{step}}^{\ell(\tau)}, \quad \gamma_{\text{step}} \in (0, 1]$$

Here the base multi-objective reward is $R_{\text{base}}(m \mid w) = w_{\text{qed}}\text{QED}(m) - 0.1 w_{\text{vina}} V_{\text{vina}}(m)$ with preference weights $w \sim \text{Dirichlet}(0.5, 0.5)$ and default $\gamma_{\text{step}} = 0.6$. Values $\gamma_{\text{step}} < 1$ steer probability mass toward shorter trajectories that preserve docking and drug-likeness quality, improving retrosynthetic recoverability.

### Loss & Training

The hierarchical policy (including the Graph Transformer) and learnable $\log Z$ are trained jointly with Adam using the Trajectory Balance (TB) loss over macro-action trajectories, conditioned on $w$ and inverse temperature $\beta$ with target reward $R_\gamma(\tau \mid w)^\beta$. The backward probability uses a fixed full-path factor $1 / N_{\text{rev}}(m)$ based on enumerated reverse routes for terminal molecule $m$, while invalid conformers or docking failures receive a fixed terminal TB log-reward of $-100$. All methods share a budget of 64,000 requested generation attempts per run (4 runs per target), evaluated on a greedily selected diversity-constrained top-100 set ($\text{QED} > 0.5$, pairwise Morgan-Tanimoto distance $> 0.5$).

## Key Experimental Results

### Main Results

Comparison on five LIT-PCBA targets reporting top-100 mean Vina docking score (kcal/mol, lower is better) and AiZynthFinder planning success rate (%, higher is better):

| Method | ALDH1 Vina / Plan% | ADRB2 Vina / Plan% | ESR_ago Vina / Plan% | ESR_antago Vina / Plan% | FEN1 Vina / Plan% | Planned Steps ↓ |
|--------|--------------------|--------------------|----------------------|-------------------------|-------------------|-----------------|
| FragGFN | -12.53 / 0.0% | -12.04 / 3.8% | -12.06 / 0.0% | -11.72 / 0.0% | -8.55 / 0.0% | 3.33* |
| FragGFN+SA | -12.18 / 1.8% | -12.20 / 24.5% | -11.61 / 5.8% | -11.53 / 1.2% | -8.24 / 0.2% | 2.00–3.74 |
| SynFlowNet (7K) | -10.13 / 49.2% | -11.04 / 54.0% | -10.61 / 57.2% | -9.82 / 51.5% | -7.61 / 69.8% | 1.43–1.64 |
| RGFN (7K) | -11.04 / 41.2% | -10.62 / 47.5% | -10.76 / 39.5% | -10.39 / 46.5% | -7.87 / 22.5% | 1.37–1.68 |
| RxnFlow (1.49M) | -11.51 / 50.2% | -11.50 / 63.8% | -11.18 / 78.2% | -10.99 / 60.5% | -7.89 / 63.2% | 1.18–1.57 |
| **HRFlowNet (1.49M)** | **-12.11 / 59.0%** | **-12.13 / 57.5%** | **-12.22 / 78.2%** | **-11.65 / 78.5%** | **-8.28 / 64.5%** | **1.11–1.29** |

### Ablation Study

Sensitivity to the reaction-depth discount $\gamma_{\text{step}}$ macro-averaged across five targets and four runs ($S_{\text{prop}} = \text{QED} - 0.1 V_{\text{vina}}$):

| $\gamma_{\text{step}}$ | $S_{\text{prop}}$ ↑ | Mean Gen. Depth | IntDiv ↑ | AiZynthFinder Plan. (%) ↑ |
|------------------------|---------------------|-----------------|----------|---------------------------|
| 1.0 (no discount) | 1.360 | 2.72 | 0.860 | 21.7 |
| 0.8 | 1.475 | 1.45 | 0.860 | 53.3 |
| 0.7 | 1.524 | 1.16 | 0.857 | 65.2 |
| **0.6 (default)** | **1.535** | **1.06** | **0.857** | **70.6** |
| 0.5 | 1.516 | 1.04 | 0.858 | 67.9 |

### Key Findings

- **Depth discounting boosts both recoverability and property score**: removing the discount ($\gamma_{\text{step}}=1.0$) pushes mean generation depth to 2.72 and collapses planning success to 21.7% while also lowering $S_{\text{prop}}$ to 1.360. Setting $\gamma_{\text{step}}=0.6$ achieves the best observed trade-off (70.6% planning success, 1.535 $S_{\text{prop}}$) while keeping internal diversity stable (0.857–0.860).
- **Consistent full-library gains over RxnFlow**: HRFlowNet improves macro-averaged Vina over RxnFlow by 0.66 kcal/mol, matches or outperforms RxnFlow on 4/5 targets in planning success (67.5% vs. 63.2% macro-average), and yields shorter planned retrosynthetic routes on all five targets (1.11–1.29 steps).
- **Non-monotonic BB-library scaling on ADRB2**: scaling from 7K to 1.49M BBs lifts late-training Unique Valid Yield from 29.69% to ~98–99% by 200K, while mean top-100 Vina peaks at 200K (-12.318) and 750K (-12.310) slightly ahead of 1.49M (-12.128), showing larger catalogs broaden discovery without monotonically improving docking under a fixed 64K budget.
- **Fixed-depth validation**: forcing exact reaction counts $\ell \in \{1,2,3,4\}$ drops random-policy planning success from 47.75% to 0.50% and target-driven five-target average from 36.65% to 8.15%, supporting reaction depth as a practical coarse complexity proxy.

## Highlights & Insights

- **Role-first bucketing before clustering**: grouping BBs by canonical reactant SMARTS before bisecting k-means guarantees every leaf inside a selected cluster is chemically valid for the chosen reaction, eliminating wasted capacity on invalid action masks while compressing scoring to $O(|\mathcal{C}_\rho| + K_{\max})$.
- **Flow-theoretic explanation for long-route bias**: the local state-tree analysis clarifies why GFlowNets drift toward deeper synthesis paths even without higher terminal rewards, motivating depth discounting directly from flow conservation rather than ad hoc heuristics.
- **Transferable pattern**: constraint-role bucketing + recursive feature clustering + FiLM-conditioned hierarchical decoding applies broadly to combinatorial RL/GFlowNet problems with million-scale constrained discrete action spaces (e.g., materials formulation or API composition).

## Limitations & Future Work

- **Strong discounting compresses routes to ~1 step**: at $\gamma_{\text{step}}=0.6$, mean generation depth drops to 1.06, meaning most outputs come from single-step couplings; targets requiring multi-step scaffold elaboration may be under-explored.
- **Static offline clustering**: the bisecting k-means hierarchy relies on fixed fingerprints and descriptors rather than target-conditioned representations, and docking scores at 1.49M slightly trail 200K under a fixed budget, leaving room for adaptive or learned hierarchical indexing.
- **In silico evaluation only**: docking scores and AiZynthFinder planning success (against the same 1.49M stock) are computational proxies and do not establish wet-lab synthesizability or binding affinity.

## Related Work & Insights

- **vs RxnFlow**: both operate on million-scale BB libraries with reaction-driven GFlowNets, but RxnFlow relies on random action subsampling at each update; HRFlowNet enables structured full-library scoring plus depth discounting, improving macro-averaged Vina by 0.66 kcal/mol with shorter planned routes.
- **vs SynFlowNet / RGFN**: flat action spaces restrict them to small ~7K BB subsets; HRFlowNet scales the accessible BB catalog by two orders of magnitude and beats both by 1.0–1.5 kcal/mol across all five targets.
- **vs FragGFN / FragGFN+SA**: fragment-based GFlowNets reach strong docking scores (e.g., -12.53 on ALDH1) but near-zero retrosynthetic planning success (0% for FragGFN, 0.2%–24.5% with SA); HRFlowNet trades a small docking margin for 57%–78% planning success.

## Rating

- Novelty: ⭐⭐⭐⭐ Clean, well-motivated role-aware hierarchical factorization paired with flow-grounded reaction-depth discounting.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across five targets, six baselines, library-size scaling (7K–1.49M), discount ablations, and fixed-depth analysis.
- Writing Quality: ⭐⭐⭐⭐ Clear structure, equations, and protocols, with some reward-matched and compute-cost comparisons deferred to the supplement.
- Value: ⭐⭐⭐⭐ Practical, open-source baseline for scaling reaction-driven molecular design to million-scale commercial building-block libraries.

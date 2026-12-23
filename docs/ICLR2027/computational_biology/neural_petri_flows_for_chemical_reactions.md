---
title: >-
  [Paper Note] Neural Petri flows for chemical reactions
description: >-
  [ICLR 2027][Computational Biology][Neural Petri Nets] Neural Petri Flow hard-wires Petri net firing rules and enabling masks while learning only the rate law or readout, unifying atom mapping, reaction classification, forward prediction, and reaction mechanism modeling with guaranteed chemical validity.
tags:
  - ICLR 2027
  - Computational Biology
  - Neural Petri Nets
  - Chemical Reaction Prediction
  - Atom Mapping
  - Reaction Mechanisms
date: 2026-12-19
content_hash: a72120626eac8f7e
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/computational_biology/neural_petri_flows_for_chemical_reactions/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/computational_biology/neural_petri_flows_for_chemical_reactions/) for clean math rendering, diagrams, and cross-venue search.

# Neural Petri flows for chemical reactions

**Conference**: ICLR 2027  
**arXiv**: [2610.08750](https://arxiv.org/abs/2610.08750)  
**OpenReview**: [https://openreview.net/forum?id=5hq5jNF4Bv](https://openreview.net/forum?id=5hq5jNF4Bv)  
**Code**: [https://github.com/daenuprobst/npf](https://github.com/daenuprobst/npf)  
**Area**: Computational Biology  
**Keywords**: neural Petri nets, chemical reaction prediction, atom mapping, reaction classification, enzymology and reaction mechanisms  
**Web**: [https://en.papernotes.org/ICLR2027/computational_biology/neural_petri_flows_for_chemical_reactions/](https://en.papernotes.org/ICLR2027/computational_biology/neural_petri_flows_for_chemical_reactions/)  

## TL;DR
Neural Petri Flow (NPF) hard-wires the Petri net firing form, enabling rule, and state equation as parameter-free layers while learning only the transition rate law or classification readout, unifying atom mapping, reaction classification, forward prediction, and elementary mechanism prediction with guaranteed valence and electron conservation for every value of its weights.

## Background & Motivation
Machine learning for chemical reactions has converged on three main paradigms, each leaving chemical validity unguaranteed. Sequence models such as Molecular Transformer and Graph2SMILES generate SMILES strings that can violate syntax or valence rules; graph-edit models such as MEGAN and GTPN modify molecular graphs step by step but usually require a fixed or supervised edit order; and electron-redistribution models such as NERF, FlowER, and MAELLE conserve total electron counts yet cannot enforce valence on every discrete output (for instance, FlowER discards roughly 5% invalid samples before ranking, while MAELLE checks only electron donors without verifying acceptor capacity). Meanwhile, existing Petri graph neural networks such as PGNN use the net purely as a message-passing scaffold whose hidden states are not valid markings and therefore carry no conservation or reachability guarantees.

The core tension is that chemical invariants—atomic valence budgets, the octet rule, and conservation of atoms and electrons—are exact structural laws, whereas neural models either try to absorb them softly from data (failing under low-data or distribution shifts) or decouple constraints from prediction by relying on external atom mappers like RXNMapper and prescribed edit orderings. As a result, atom mapping, reaction classification, and forward prediction rarely share a single mathematically grounded representation.

This paper turns directly to Petri net theory: discrete, continuous, and stochastic net semantics all share the firing form $m' = m + C\sigma$, the state equation, and the enabling rule, leaving only the transition rate law free to be learned. The authors prove that conserving all $P$-invariants forces the firing form and that maintaining non-negative markings forces the enabling rule on any continuous, local, shared rate law. **Core idea: introduce Neural Petri Flow (NPF), which models a chemical reaction on a parameter-free valence net (bond orders as tokens) or electron net (electrons as tokens), hard-wires the state equation and enabling mask, and learns only the rate law or a state-equation difference readout—guaranteeing valid outputs for all weights while unifying atom mapping, reaction classification, forward prediction, and mechanism prediction through a single unordered firing vector $\sigma$.**

## Method

### Overall Architecture
NPF represents a chemical reaction as two markings on a single parameter-free Petri net: the precursor marking $m_A$ and the product marking $m_B$, linked by the state equation $P_\pi m_B = m_A + C\sigma$, where $C$ is the fixed incidence matrix and $\sigma$ is an unordered firing-count vector of elementary bond or electron changes. On the valence net, atom mapping solves the inverse problem for the minimum firing vector $\sigma^*$ with zero trainable parameters; reaction classification either applies a map-free state-equation difference readout or reads $\sigma^*$ directly; and forward prediction plays a sequential token game where a learned rate law fires one bond change at a time under an enabling mask. Replacing bond-order tokens with electrons and valence budgets with octet/charge windows turns the exact same token game into an electron net for elementary reaction mechanisms.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Precursors & Products<br/>(Molecular Graph / Kekulé Structure)"] --> B["Valence & Electron Net Construction<br/>Fixed Incidence Matrix C & Invariants"]
    B -->|Inverse: Atom Mapping| C["Minimum Firing Vector Atom Mapping<br/>Parameter-Free Branch-and-Bound for σ*"]
    B -->|Map-Free Classification| D["State-Equation Difference Readout<br/>Exact Cancellation of Far Spectators"]
    C -->|Unordered Training Targets Σ*| E["Enabled-Masked Token Game<br/>Sequential Bond or Electron-Arrow Firings"]
    C -->|Mapped Classification| D
    D --> F["Reaction Class / EC Number"]
    E --> G["Valid Products / Elementary Pathways"]
```

### Key Designs

**1. Valence & Electron Net Construction: compiling chemical conservation and valence rules into parameter-free Petri nets**

To ensure that no weight configuration—even untrained random weights—can produce chemically illegal states, the authors first construct a heavy-atom valence net with no trainable parameters. Every atom pair $(i, j)$ has a bond place $B_{ij}$ holding bond-order tokens ($1$ for single, $2$ for double, $3$ for triple, and $3/2$ for aromatic), while every atom $i$ has a slack place $S_i$ holding its free valence (hydrogen count, negative formal charge, plus an element-specific capacity of $1$ for N/O/halogens, $2$ for S/P, and $0$ for C). Forming a bond of order $\delta$ consumes $\delta$ tokens from both $S_i$ and $S_j$ and places $\delta$ tokens on $B_{ij}$, while breaking a bond runs in reverse. Its incidence matrix $C$ makes every atomic valence budget $x^{(i)\top} m = \sum_j b_{ij} + s_i$ a $P$-invariant, and Proposition 1 proves that preserving all $P$-invariants at every marking forces the state update to take the firing form $u(m) = Cv(m)$.

For elementary reaction mechanisms where hydrogens and single- or paired-electron shifts must be tracked explicitly, the authors construct an electron net on Kekulé structures. Each atom place holds non-bonding electrons, each bond place holds shared electrons (two per single bond), and transitions move either one electron (fish-hook arrow) or two electrons (curly arrow) between an atom place and a bond place. Total electrons are a $P$-invariant, enabling enforces element-wise shell capacities (octet/expanded octet) and formal charge windows learned as bounds from training steps, and STOP is enabled only when every formal charge is an integer within its window and every bond place holds an integer number of electron pairs. Every end marking is therefore a valid Lewis structure by construction without any post-hoc filter.

**2. Minimum Firing Vector Atom Mapping: parameter-free branch-and-bound for provably optimal bond-change sets**

Most neural reaction predictors rely on pretrained atom mappers such as RXNMapper, whose accuracy degrades on enzymatic and out-of-domain reactions. Using the state equation $P_\pi m_B - m_A = C\sigma(\pi)$, NPF casts atom mapping as finding the cheapest firing vector under the principle of minimum chemical distance with no continuous learned parameters. A three-level lexicographic cost ranks candidate injections $\pi$: level 1 counts bonds formed and broken (treating C–H hydrogens as explicit bond places while ignoring labile hydrogens on heteroatoms); level 2 breaks ties by bond-order changes on kept bonds and formal-charge changes; and level 3 breaks remaining ties using three chemical counts selected on 200 Golden reactions (total absolute carbon oxidation-state change, aromatic carbon–heteroatom bond switches, and switches between an electron sink and a non-carbon atom).

To avoid factorial search, a branch-and-bound solver places product atoms onto matching-element precursor atoms one by one, lower-bounding the remaining cost via linear assignment over atom neighborhoods while opening the net with unit-cost source transitions when reactants are missing. On the Golden benchmark, the solver proves global optimality for 100.0% of reactions within 60 s (median runtime 0.02 s per reaction) and outputs up to 8 tied optimal firing vectors $\Sigma^*$, giving the forward model an unambiguous, mapper-free training target.

**3. State-Equation Difference Readout: map-free reaction classification invariant to distant spectators**

In reaction and enzyme commission (EC) classification, molecules often carry large spectator substituents far from the reaction center, causing standard side-pooling readouts $\rho(\sum_B \psi, \sum_A \psi)$ to drift. NPF instead applies a local $K$-round bond message-passing encoder (without global attention) independently to both sides and subtracts their summed atom and bond descriptors:

$$r = \sum_{i \in V_B} \psi_B(i) - \sum_{j \in V_A} \psi_A(j)$$

Proposition 3 proves that any matched atom farther than $R$ bonds from every changed atom or bond ($R=K$ for atom terms, $R=K+1$ for bond terms) has isomorphic $R$-ball neighborhoods in reactants and products and cancels identically. The readout $r$ thus depends strictly on the reaction center, its $R$-bond neighborhood, and leaving atoms without ever computing an atom map $\pi$ or firing vector $\sigma$ at test time, and is strictly invariant to identical substituents attached more than $2R$ bonds away. Because unmapped solvents and catalysts do not cancel, a precursor participation gate $w_M \in (0, 1)$ trained on mapper supervision routes spectator molecules to a separate vector; when atom maps are available at test time, a second classifier reads the firing vector $\hat{\sigma}$ directly with one learned term per fired transition.

**4. Enabled-Masked Token Game: unordered sequential firing with count-equivalent beam merging**

Rather than predicting all bond edits in one shot, NPF generates products by playing the embedded jump chain of a stochastic Petri net one transition at a time:

$$\operatorname{Pr}(t \mid m) = \frac{\lambda_{\theta,t}(m)\,[t \text{ enabled at } m]}{\lambda_{\theta,\mathrm{STOP}}(m) + \sum_{t'} \lambda_{\theta,t'}(m)\,[t' \text{ enabled at } m]}$$

The learned rate law $\lambda_\theta$ combines message passing with multi-layer self-attention over the entire current marking (augmented with dynamic hydrogen counts and fired-bond flags) to score candidate transitions and STOP. Because chemical reactivity is global rather than local to input places, enabling is imposed directly as a mask: on the valence net, a bond-forming transition requires available slack plus a half-token tolerance (for aromatic bond order $3/2$), and each bond place is re-typed at most once. Lemma 2 proves that any valid product within the valence budgets admits an enabled firing sequence (breaking bonds before forming them), so the mask eliminates illegal edit orders without ever eliminating a valid product, while Proposition 4 guarantees that every visited marking is reachable for all weights and no carbon with budget four ever receives a fifth bond. At inference, beam search keys hypotheses by their firing vector $\sigma$ to merge count-equivalent firing orders and sum their probabilities, followed by five conservation-based decoding rules that recover hydrogens, charges, and omitted by-products.

### Loss & Training
Training the token game requires no canonical edit order: for each reaction, a target $\sigma^*$ is drawn from the tied optimal set $\Sigma^*$ ($|\Sigma^*| \le 8$), a random sub-vector $\sigma_F \le \sigma^*$ is applied to reach $m_A + C\sigma_F$, and the loss minimizes $-\log \sum_t \operatorname{Pr}(t \mid m_A + C\sigma_F)$ over all enabled transitions that extend any $\sigma^* \in \Sigma^*$ containing $\sigma_F$ (plus STOP when $\sigma_F \in \Sigma^*$). All models use AdamW with a one-cycle schedule and gradient norm clipping at 1.0: the USPTO-480K forward model has width 256 (8 message-passing + 8 attention layers, 9.8M parameters) trained for 60 epochs at peak LR $4\times 10^{-4}$; the FlowER electron net has width 256 (6 message-passing + 6 attention layers, 8.2M parameters) trained for 12 epochs at peak LR $5\times 10^{-4}$ with size-sorted batches up to $2\times 10^6$ padded atom pairs; and classifiers omit attention (width 128, 3 message-passing rounds) with a 0.5-weighted BCE loss on the participation gate.

## Key Experimental Results

### Main Results

**Table 1: Forward Reaction Prediction (USPTO-480K) and Elementary Mechanism Prediction (FlowER)**

| Task / Dataset | Model | Params | Top-1 (%) | Top-3 (%) | Top-5 (%) | Pathway Top-1 (%) | Valid SMILES (%) |
|---|---|---|---|---|---|---|---|
| USPTO-480K | Molecular Transformer | – | 88.6 | 93.5 | 94.2 | – | – |
| USPTO-480K | Graph2SMILES | – | 90.3 | 94.0 | 94.8 | – | – |
| USPTO-480K | MEGAN (Graph edits) | – | 86.3 | 92.4 | 94.0 | – | – |
| USPTO-480K | NERF (Electron edits) | – | 90.7 | 93.3 | 93.7 | – | – |
| USPTO-480K | MAELLE (Electron flow) | – | 87.2 | 93.0 | 93.9 | – | – |
| USPTO-480K | **NPF (Net targets, Ours)** | 9.8M | 87.7 | 92.7 | 93.7 | – | 99.897 (100% valence-valid) |
| FlowER | Molecular Transformer | 12M | 88.75 | 98.42 | 98.92 | 88.31 | 70.2 |
| FlowER | Graph2SMILES | 18M | 89.09 | 98.08 | 98.66 | 92.51 | 76.3 |
| FlowER | FlowER-large | 16M | 89.74 | 98.66 | 99.13 | 92.50 | ~95 (filtered) |
| FlowER | NPF Arrow Net (pairs only) | 7.3M | 88.85±0.04 | 97.33±0.07 | 97.71±0.14 | 90.54±0.05 | **100** |
| FlowER | **NPF Electron Net (Ours)** | 8.2M | **90.47±0.09** | **99.08±0.08** | **99.46±0.14** | **94.49±0.36** | **100** |

**Table 2: Atom Mapping (SynRXN / Golden / EnzymeMap) and Reaction / EC Classification (Schneider50k / ECREACT / CARE)**

| Task / Benchmark | Metric | NPF (Ours) | Strong Baselines | Gain / Note |
|---|---|---|---|---|
| Atom Mapping · Golden (1,760) | Full CGR isomorphism acc. | **88.81%** | RXNMapper: 85.57% | +3.24 pp ($p<0.001$), zero learned weights |
| Atom Mapping · SynRXN Golden / Recon3D | Reaction-center acc. | **89.70%** / **57.85%** | GraphormerMapper: 89.59% / 34.82% | Leads all learned mappers on Recon3D by ≥7.1 pp |
| Atom Mapping · EnzymeMap (41,510) | Reaction-center acc. | **88.70%** | RXNMapper: 77.92% | +10.78 pp ($p<0.001$) |
| Classification · Schneider50k (50 classes) | Accuracy | **98.80±0.04%** | PGNN (firing vec): 98.64% / DRFP+MLP: 95.52% | Firing vector adds +1.12 pp over map-free readout (97.68%) |
| EC Classification · ECREACT (Enzyformer split) | EC3 / EC4 acc. | **90.20%** / **75.75%** | Enzyformer: 84.6% / – | +5.6 pp at EC3; +4.5 / +4.3 pp at EC1 / EC2 |
| EC Classification · CARE Task 2 (easy) | EC4 acc. | **70.23%** (mapped) / 67.85% (no map) | DRFP sim: 59.3% / CREEP+text: 60.3% | Structure-only NPF leads full EC4 by ~10 pp |

### Ablation Study

**Table 3: Equal-Size Component Ablations on Schneider50k and USPTO-MIT**

| Component / Variant | Benchmark & Metric | NPF (with Petri component) | Equal-Size Generic / Ablation | Note |
|---|---|---|---|---|
| Sequential Firing (Token Game) | Schneider50k Forward Top-1 (full / 1,995) | **93.34±0.28%** / **84.31±0.71%** | One-shot: 79.72% / 66.28% | Greedy valence repair on one-shot only reaches 81.60% |
| Enabling Mask (Prop. 4) | Schneider50k Top-1 / Valence-valid (%) | 93.34% / **100%** (all weights) | No mask: 93.06% / 99.98% | Zero accuracy cost ($p=0.22$); unmasked violations rise to 0.16% on 5k USPTO shift |
| Mapper Targets $\Sigma^*$ | USPTO-MIT 10% Greedy / Beam Top-1 | **79.72%** / **80.08%** | Supplied maps: 78.57% / 79.05% | Single mapper vector gets 79.15%; tied-set marginalization adds +0.57 pp |
| Pure State-Equation Readout (Prop. 3) | Far-methyl flip rate / 250-label acc. | **0.00%** / **61.19%** | Generic pooling: 0.27% / 32.14% | Huge low-data gain; larger-molecule drop (67.43%) fixed by gate (71.55%) |
| Firing-Vector Classifier | Schneider50k 250-label acc. | **81.19%** | Generic head: 48.99% / CGR D-MPNN: 39.56% | Strongly outperforms equal-size CGR D-MPNN ($p<0.001$) |

### Key Findings
- **Sequential token-game decoding drives the largest accuracy jump, while the enabling mask gives a free guarantee**: Firing one bond change at a time raises Schneider50k greedy Top-1 by +13.62 pp over an equal-size one-shot predictor (79.72% → 93.34%). Meanwhile, adding the enabling mask incurs no accuracy penalty ($p=0.22$) while turning an empirical regularity into an exact guarantee that holds even with untrained weights (0 violations on 256 test reactions) and under domain shift to USPTO-MIT.
- **Strong low-data sample efficiency**: Trained on just 1% of USPTO-480K (4,090 reactions), Molecular Transformer collapses to 0.16% Top-1, whereas NPF reaches 67.44% Top-1 and 80.45% Top-5. On 250-label Schneider50k classification, the pure readout and firing-vector head outperform their generic counterparts by ~29 pp and ~32 pp, respectively.
- **Single-electron transitions explain the electron net's lead on FlowER**: Restricting transitions to electron pairs (arrow net) drops Top-1 from 90.47% to 88.85%, and the entire 1.62 pp gap comes from the 1.79% of test steps moving single electrons (such as radical steps and palladium–phosphine dative bonds), where the electron net scores 91.08% and lands within 0.8 pp of the 91.27% dataset upper limit.
- **Structural invariance does not automatically improve size extrapolation**: When trained on smaller molecules and tested on the largest quartile of Schneider50k, the pure readout slightly trails the generic readout (67.43% vs 71.76%) and only matches it (71.55%) once the participation gate is added.

## Highlights & Insights
- **Learning strictly what Petri net theory leaves free**: Rather than treating a Petri net as a generic bipartite GNN graph, Propositions 1 and 2 prove that conservation and non-negativity force the firing form and enabling rule, cleanly isolating the neural network to the transition rate law.
- **A single unordered firing vector $\sigma$ closes the reaction-modeling loop**: The parameter-free branch-and-bound mapper beats the 2.8M-reaction pretrained RXNMapper on curated organic and enzymatic sets, supplies tied optimal targets $\Sigma^*$ directly to the forward token game, and pairs with count-equivalent beam merging to remove both external-mapper dependence and edit-order supervision.
- **Cross-domain transferability to continuous conservation systems**: Appendix C shows that the continuous-time NPF layer directly transfers to *E. coli* $^{13}$C metabolic flux inference, slashing stoichiometric balance residuals from 1,009–2,216 (PGNN) down to 0.006 mmol/gDW/h while generalizing across carbon sources—pointing to broad applicability in catalytic kinetics, metabolic engineering, and resource-conserving scheduling.

## Limitations & Future Work
- **Missing stereochemistry and non-minimal multi-step routes**: Neither the valence net nor the electron net models stereochemistry. Moreover, minimum-chemical-distance mapping systematically misses non-minimal multi-step or one-pot mechanisms (12.7% of curated Golden maps changing $\ge 7$ places are non-minimal), and bond-forming/breaking cycles lying in $\ker C$ are fundamentally unobservable from start/end markings alone.
- **Half-token aromatic tolerance and rule-based decoding edge cases**: Keeping aromatic bonds at order $3/2$ requires a half-token slack tolerance, leaving 41 of 39,994 USPTO-480K predictions (~0.10%) unable to sanitize in RDKit, and hydrogen/charge recovery relies on five post-hoc conservation rules (96.6% reconstruction on USPTO-MIT; 0.15% of atoms violate the conserved count). Moving fully to the Kekulé valence net (Appendix B) or all-atom electron net is a natural next step.
- **Trailing sequence and non-autoregressive models at full-data USPTO-480K Top-1**: With 400k training reactions, NPF's 87.7% Top-1 still trails NERF (90.7%) and Graph2SMILES (90.3%), partly because reactions whose minimum mapping fails to decode are excluded from training; stronger global reagent/condition encoding or pretraining could close this gap.

## Related Work & Insights
- **vs PGNN (Ademovic Tahirovic et al., 2025)**: PGNN passes continuous hidden messages over places and transitions without enforcing $P$-invariants or non-negative enabling (yielding >1,000 balance residuals on metabolic fluxes); NPF evolves true markings via $m' = m + C\sigma$, guaranteeing exact conservation and out-of-distribution transfer.
- **vs FlowER (Joung et al., 2025) & MAELLE (Xuan-Vu et al., 2026)**: Both conserve total electrons, but FlowER relies on post-hoc filtering to discard ~5% invalid samples and MAELLE checks only donor-site enabling while training on RXNMapper maps; NPF's electron net enforces octet and charge-window enabling at every step, achieving 100% valid Lewis structures and higher FlowER step/pathway Top-1 with half the parameters (8.2M vs 16M).
- **vs Graph2SMILES (Tu & Coley, 2022) & Molecular Transformer (Schwaller et al., 2019)**: Sequence models retain a Top-1 edge on full USPTO-480K, yet collapse at 1% training data (0.16% vs 67.44%) and produce only 70%–79% valid SMILES and 17%–33% atom/proton/electron-conserving outputs on FlowER, whereas NPF trades a small full-data margin for strong low-data generalization and hard physical guarantees.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Rigorously proves and compiles Petri net firing forms, enabling rules, and state equations into parameter-free layers, unifying four chemical reaction tasks around one firing vector.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans organic and enzymatic atom mapping, reaction and EC classification, USPTO-480K, FlowER mechanisms, and *E. coli* metabolic fluxes, backed by equal-size component ablations and statistical tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally cohesive interplay of formal propositions, chemical intuition, and candid reporting of limitations such as aromatic tolerance and size-shift behavior.
- Value: ⭐⭐⭐⭐⭐ Delivers both a strong parameter-free atom mapper and a 100%-valid mechanism predictor, plus a general blueprint for neural architectures that obey conservation laws for all weight values.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] CRNDiff: Count-Native Diffusion Framework via Chemical Reaction Networks](crndiff_count-native_diffusion_framework_via_chemical_reaction_networks.md)
- [\[NeurIPS 2025\] Beyond Chemical QA: Evaluating LLM's Chemical Reasoning with Modular Chemical Operations](../../NeurIPS2025/computational_biology/beyond_chemical_qa_evaluating_llms_chemical_reasoning_with_modular_chemical_oper.md)
- [\[ICLR 2027\] BrainWideBench: Benchmarking large-scale pretraining and across-animal transfer in multi-region neural recordings](brainwidebench_benchmarking_large-scale_pretraining_and_across-animal_transfer_i.md)
- [\[NeurIPS 2025\] Amortized Sampling with Transferable Normalizing Flows](../../NeurIPS2025/computational_biology/amortized_sampling_with_transferable_normalizing_flows.md)
- [\[ICLR 2026\] PETRI: Learning Unified Cell Embeddings from Unpaired Modalities via Early-Fusion Joint Reconstruction](../../ICLR2026/computational_biology/petri_learning_unified_cell_embeddings_from_unpaired_modalities_via_early-fusion.md)

</div>

<!-- RELATED:END -->

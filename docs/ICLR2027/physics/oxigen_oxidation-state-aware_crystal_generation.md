---
title: >-
  [Paper Note] OxiGen: Oxidation-State-Aware Crystal Generation
description: >-
  [ICLR 2027][Physics & Scientific Computing][Crystal Generation] OxiGen introduces an oxidation-state-aware crystal diffusion model that enforces exact global charge neutrality via dynamic programming over a finite-state automaton, substantially improving oxidation-state fidelity and S.U.N. rate.
tags:
  - ICLR 2027
  - Physics & Scientific Computing
  - Crystal Generation
  - Oxidation States
  - Discrete Diffusion
date: 2026-12-19
content_hash: 22be9a656fb85428
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/oxigen_oxidation-state-aware_crystal_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/oxigen_oxidation-state-aware_crystal_generation/) for clean math rendering, diagrams, and cross-venue search.

# OxiGen: Oxidation-State-Aware Crystal Generation

**Conference**: ICLR 2027  
**arXiv**: [2610.08296](https://arxiv.org/abs/2610.08296)  
**OpenReview**: [https://openreview.net/forum?id=EYa8WSk9aA](https://openreview.net/forum?id=EYa8WSk9aA)  
**Area**: Physics & Scientific Computing  
**Keywords**: crystal generation, oxidation states, discrete diffusion, finite-state automaton, charge neutrality  
**Web**: [https://en.papernotes.org/ICLR2027/physics/oxigen_oxidation-state-aware_crystal_generation/](https://en.papernotes.org/ICLR2027/physics/oxigen_oxidation-state-aware_crystal_generation/)  

## TL;DR
OxiGen is an oxidation-state-aware crystal diffusion model that explicitly generates element-oxidation-state species and enforces exact global charge neutrality during sampling via dynamic programming over a finite-state automaton, substantially improving oxidation-state fidelity and the rate of stable, unique, and novel (S.U.N.) crystals.

## Background & Motivation
Generative models for inorganic crystals—such as DiffCSP, MatterGen, FlowMM, OMatG, and Crystalite—aim to accelerate inverse design for solid-state batteries, photovoltaics, and electrocatalysis by directly generating unit-cell compositions, fractional coordinates, and lattice matrices. Most recent work evaluates generated structures primarily by predicted energy above the convex hull ($E_{\mathrm{hull}}$), yet low predicted $E_{\mathrm{hull}}$ does not guarantee experimental realisability: even on-hull candidates from large-scale discovery pipelines like GNoME can exhibit chemically improbable oxidation-state assignments. Standard compositional validity checks (e.g., SMACT) only test whether *at least one* charge-neutral oxidation-state assignment exists, ignoring how frequently those oxidation states actually appear in synthesised materials; as a result, existing models frequently produce crystals that can only be charge-balanced using rare oxidation states.

The core tension is that leaving oxidation states implicit prevents a generative model from learning empirical oxidation-state frequencies directly from training data, whereas explicitly generating element-oxidation-state pairs ("species") breaks global charge neutrality under standard factorised discrete diffusion. Because a denoiser predicts site-wise distributions independently conditioned on the noisy crystal, simultaneously unmasking multiple sites during reverse diffusion routinely produces assignments whose charges do not sum to zero. Prior attempts either omit atomic coordinates (Crystal-GFN), rely on external RL filtering without modelling oxidation states internally, or split composition and structure generation into separate models (CrysVCD), rather than enforcing charge neutrality inside a single end-to-end crystal diffusion model.

This paper's angle exploits the simple additive structure of charge neutrality: after assigning species to the first $i$ atomic sites, whether the remaining sites can balance the crystal depends only on the cumulative charge, which maps directly onto a layered finite-state automaton. **Core idea: replace element-only tokens with explicit element-oxidation-state species in a crystal diffusion model, and attach a structured output layer performing dynamic programming over a finite-state automaton for exact charge-neutral sampling and MAP decoding.**

## Method

### Overall Architecture
OxiGen adapts the SE(3)-equivariant MatterGen crystal diffusion backbone (GemNet-dT), keeping its wrapped-normal fractional-coordinate diffusion and symmetric-lattice variance-preserving diffusion intact while replacing atomic-element diffusion with continuous-time absorbing-state masked diffusion (MDLM) over element-oxidation-state species. Because public databases like MP-20 lack complete site-level oxidation-state labels, the authors first train a structure-aware predictor (CrystaliteOS) with structured Viterbi decoding to curate the MP-20-OS dataset. During generation, each reverse diffusion step passes the denoiser's site-wise species probabilities through a finite-state automaton structured output layer to draw an exact charge-neutral clean species assignment, which then drives the absorbing-state reverse posterior jointly with coordinate and lattice updates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Data Curation: CrystaliteOS<br/>Structured Viterbi labelling of MP-20-OS"] --> B["Species Representation & Joint Diffusion<br/>Element-oxidation-state + coords/lattice"]
    B --> C["GemNet-dT Denoiser<br/>Predicts factorised species probs & scores"]
    C --> D["FSA Structured Output Layer<br/>Backward DP exact charge-neutral sampling"]
    D --> E["Absorbing-State Posterior Step<br/>Jointly update species, coords & lattice"]
    E -->|Continue reverse steps| C
    E -->|t = 0| F["Charge-Neutral Crystal Structure"]
```

### Key Designs

**1. CrystaliteOS Labelling & Mixed-Valence-Restricted Viterbi Decoding: Solving the lack of ground-truth oxidation-state labels**

Training an oxidation-state-aware generator requires site-level oxidation-state annotations that are missing from MP-20. The authors adapt the Crystalite geometry-enhanced transformer into CrystaliteOS by removing diffusion-time conditioning and adding a per-site linear classifier over an oxidation-state vocabulary of 90 elements and integer charges $\{-5,\dots,-1,+1,\dots,+8\}$ curated via SMACT v4.0.0 ICSD-24 (`consensus=6`). Unlike composition-only predictors such as BERTOS, CrystaliteOS consumes the full 3D crystal geometry to resolve local coordination environments.

Independent per-site argmax decoding still violates charge neutrality on ~5.6% of test crystals and can assign invalid mixed valences. CrystaliteOS therefore applies the paper's finite-state automaton Viterbi decoder with an exact mixed-valence restriction: for any element outside SMACT's known mixed-valence set, all sites of that element are collapsed into a single automaton transition whose weight is the product of site probabilities and whose charge increment is multiplicity times oxidation state ($n_a z$), while mixed-valence elements retain one transition per site. Using this predictor (with pure metallic alloys assigned charge 0 by convention and infeasible/implausible cases filtered out), MP-20 is curated into MP-20-OS with 42,576 structures.

**2. Species Representation & Continuous-Time Masked Diffusion: Learning empirical oxidation-state frequencies directly**

Representing each site solely by its chemical element forces oxidation states to be recovered post hoc, encouraging compositions that rely on uncommon oxidation states. OxiGen instead represents each site by a discrete species token $s=(a,z)$ pairing element identity $a$ with integer oxidation state $z$, yielding 428 valid species (including $z=0$ for metals) plus one absorbing mask token (429 states total). In GemNet-dT, each atomic node is initialised by summing a learned element embedding and a scaled oxidation-state embedding, $e = e_{\mathrm{element}} + \omega_{\mathrm{os}} e_{\mathrm{os}}$ (with learned scalar $\omega_{\mathrm{os}}$ initialised to 1), while a single linear output head predicts logits over the joint species vocabulary.

For the discrete corruption process, OxiGen replaces MatterGen's discrete-time D3PM with continuous-time absorbing-state MDLM using a numerically stabilised linear schedule $\alpha_t = 1 - (1-\epsilon)t$. Following standard MDLM parameterisation, the denoiser assigns zero probability to the mask token and deterministically copies already-unmasked sites, so only masked sites contribute to the denoising loss. Fractional-coordinate diffusion (wrapped-normal VE diffusion scaled by $N^{-1/3}$) and polar-decomposed symmetric lattice diffusion remain unchanged from MatterGen, keeping the architectural modification minimal and portable.

**3. Finite-State Automaton Structured Output Layer: Enforcing exact global charge neutrality via dynamic programming**

Even with species tokens, the denoiser outputs a factorised distribution $p_\theta(\boldsymbol{S}_0 \mid \boldsymbol{M}_t, t) = \prod_{i=1}^N p_{\theta,i}(s_{0,i} \mid \boldsymbol{M}_t, t)$; when a finite-step reverse transition unmasks multiple sites at once, independent sampling violates charge neutrality on over 60% of generated crystals. OxiGen restricts this factorised distribution to the charge-neutral support:

$$\widetilde{p}_{\theta}(\boldsymbol{S}_0 \mid \boldsymbol{M}_t, t) = \frac{1}{Z_\theta(\boldsymbol{M}_t, t)} \mathbbm{1}\!\left[\sum_{i=1}^{N} z(s_{0,i}) = 0\right] \prod_{i=1}^{N} p_{\theta,i}(s_{0,i} \mid \boldsymbol{M}_t, t)$$

Computing $Z_\theta$ naively is exponential in $N$, but because charge neutrality depends only on the commutative sum of oxidation states, it can be represented as an $N$-layer finite-state automaton whose states are cumulative charges $c_i = \sum_{j=1}^i z(s_{0,j})$ with initial state $c_0=0$, accepting state $c_N=0$, and transition $c_i = c_{i-1} + z(s_{0,i})$. Running a backward dynamic-programming pass computes the backward weights $B_i(c)$—the total probability mass of suffix assignments completing charge $c$ to zero—via $B_{i-1}(c) = \sum_{s \in \mathcal{S}} p_{\theta,i}(s \mid \boldsymbol{M}_t, t) B_i(c + z(s))$ in $O(N^2 |\mathcal{S}| (z_{\max}-z_{\min}))$ time, invariant to atomic site ordering.

At each reverse diffusion step, OxiGen draws a complete charge-neutral clean assignment $\hat{\boldsymbol{S}}_0$ sequentially for $i=1,\dots,N$ from the exact conditional distribution:

$$\widetilde{p}_{\theta}\!\left(s_{0,i}=s \mid c_{i-1}, \boldsymbol{M}_t, t\right) = \frac{p_{\theta,i}(s \mid \boldsymbol{M}_t, t)\, B_i(c_{i-1} + z(s))}{B_{i-1}(c_{i-1})}$$

The intermediate $B_i(c_i)$ factors telescope, proving that $\hat{\boldsymbol{S}}_0$ is an exact sample from $\widetilde{p}_\theta$ with 100% charge neutrality; $\boldsymbol{S}_r$ is then sampled from the tractable absorbing posterior $q(\boldsymbol{S}_r \mid \boldsymbol{S}_t, \hat{\boldsymbol{S}}_0)$. This preserves coupling across simultaneously unmasked sites while adding only +6.52% sampling time overhead. Replacing sums with maxima in the same automaton yields exact charge-neutral Viterbi MAP decoding (used in CrystaliteOS).

### Loss & Training
By default, OxiGen trains with the standard factorised continuous-time MDLM NELBO over masked sites weighted by $\lambda(t) = -\alpha_t'/(1-\alpha_t)$, combined with MatterGen's lattice and coordinate losses at weights $1.0 / 0.1 / 0.01$ (Adam, $lr=10^{-4}$, batch size 512, 900 epochs, ~3.5 hours on four NVIDIA GH200 GPUs). Although the authors also derive a structured continuous-time NELBO $\mathcal{L}_{\mathrm{neutral}}$ using exact forward-backward one-site marginals $\widetilde{p}_{\theta,i}$, ablations show it adds +25.52% training overhead without consistent gains, so the structured output layer is applied only at sampling time. For band-gap conditional generation, OxiGen is full-model fine-tuned (200 epochs, conditional dropout 0.2) with sinusoidal property embeddings and zero-initialised MLP adapters, using classifier-free guidance ($\gamma=2$) on both continuous scores and discrete species predictions.

## Key Experimental Results

### Main Results
On de novo crystal generation trained on MP-20-OS across five random seeds (10,240 generated structures per seed), OxiGen outperforms all five baselines across every oxidation-state fidelity metric—SMACT compositional validity (Comp. Val.), oxidation-state frequency score ($f_{\mathrm{OS}}$), and element-wise Jensen-Shannon distribution distance ($d_{\mathrm{OS}}$)—while achieving the highest S.U.N. rate ($E_{\mathrm{hull}} \le 0.1$ eV/atom) and lowest relaxation RMSD:

| Method | Comp. Val. (%) ↑ | $f_{\mathrm{OS}}$ (%) | $d_{\mathrm{OS}}$ ↓ | S.U.N. (%) ↑ | $E_{\mathrm{hull}}$ (eV/atom) ↓ | RMSD (Å) ↓ |
|--------|------------------|-----------------------|---------------------|--------------|---------------------------------|------------|
| MP-20-OS (Test) | 91.73 | 53.78 | – | – | – | – |
| DiffCSP | 78.47 ± 2.55 | 35.67 ± 1.05 | 0.1566 ± 0.0037 | 18.24 ± 1.38 | 0.2007 ± 0.0101 | 0.3555 ± 0.0427 |
| MatterGen | 81.18 ± 0.94 | 37.89 ± 1.02 | 0.1537 ± 0.0039 | 24.54 ± 0.91 | 0.1799 ± 0.0085 | 0.1747 ± 0.0203 |
| FlowMM | 79.87 ± 0.20 | 37.34 ± 0.65 | 0.1626 ± 0.0037 | 13.85 ± 0.39 | 0.2481 ± 0.0104 | 0.6704 ± 0.0347 |
| OMatG | 82.32 ± 0.48 | 43.08 ± 0.35 | 0.1284 ± 0.0060 | 19.03 ± 0.78 | 0.1831 ± 0.0030 | 0.5244 ± 0.0278 |
| Crystalite | 82.66 ± 0.51 | 42.45 ± 1.04 | 0.1350 ± 0.0017 | 22.83 ± 0.76 | **0.1437 ± 0.0083** | 0.2496 ± 0.0198 |
| **OxiGen** | **90.65 ± 0.94** | **53.01 ± 0.96** | **0.0911 ± 0.0028** | **26.38 ± 1.01** | 0.1575 ± 0.0080 | **0.1679 ± 0.0117** |

On the composition-disjoint ICSD oxidation-state prediction benchmark (2,782 test crystals), CrystaliteOS with structured Viterbi decoding achieves 100.00% charge neutrality, 98.74% site accuracy, and 96.00% crystal accuracy, outperforming BVAnalyzer (86.02% crystal accuracy, 9.1% failure rate) and BERTOS (90.93% crystal accuracy, 92.83% neutrality). On the standardised LeMat-GenBench leaderboard (pre-relaxed group), OxiGen also achieves the highest validity (99.6%), uniqueness (98.5%), and M.S.U.N. rate (26.7%).

### Ablation Study
Isolating the species representation, structured sampling, and structured training under the same MDLM framework (5-seed mean ± std):

| Config (Repr. / Struct. Train / Struct. Sample) | Charge Neutrality (%) ↑ | Comp. Val. (%) ↑ | $f_{\mathrm{OS}}$ (%) | $d_{\mathrm{OS}}$ ↓ | S.U.N. (%) ↑ | Crystal Agreement (%) ↑ |
|-------------------------------------------------|-------------------------|------------------|-----------------------|---------------------|--------------|-------------------------|
| Element / ✗ / ✗ | – | 81.12 ± 0.46 | 37.78 ± 1.16 | 0.1589 ± 0.0050 | 25.21 ± 0.60 | – |
| Species / ✗ / ✗ | 39.08 ± 2.60 | 82.31 ± 0.77 | 40.54 ± 1.29 | 0.1368 ± 0.0047 | 26.08 ± 0.92 | 33.57 ± 2.29 |
| **Species / ✗ / ✓ (OxiGen)** | **100.00 ± 0.00** | 90.65 ± 0.94 | **53.01 ± 0.96** | 0.0911 ± 0.0028 | **26.38 ± 1.01** | **72.47 ± 1.40** |
| Species / ✓ / ✓ | **100.00 ± 0.00** | **90.70 ± 0.67** | 52.65 ± 0.76 | **0.0874 ± 0.0029** | 25.62 ± 0.69 | 71.49 ± 1.32 |

### Key Findings
- **Species representation alone is insufficient; structured sampling drives the gain**: switching from elements to unconstrained species yields only modest improvements ($f_{\mathrm{OS}}$ 37.78% → 40.54%) with 60.9% of generated assignments violating charge neutrality. Enabling structured sampling restores 100% neutrality, lifts Comp. Val. by +8.34 points to 90.65%, brings $f_{\mathrm{OS}}$ to 53.01% (closely matching the 53.78% test set), and more than doubles full-crystal agreement with CrystaliteOS (33.57% → 72.47%).
- **Inference-only constraint enforcement is more cost-effective**: structured training requires both forward and backward DP passes (+25.52% epoch time) yet slightly lowers S.U.N. (25.62% vs 26.38%) compared with inference-only structured sampling (+6.52% sampling time).
- **Strong robustness under sparse property conditioning**: when fine-tuned for band-gap targets of 1, 3, 5, and 7 eV, MatterGen's compositional validity drops sharply in the sparse high-band-gap regime, whereas OxiGen maintains consistently high validity, outperforms MatterGen on S.U.N. at every target (e.g., 43.55% vs 31.05% at 3 eV; 42.97% vs 31.54% at 5 eV), and achieves lower band-gap RMSE at 3, 5, and 7 eV.

## Highlights & Insights
- **Exact neuro-symbolic inference from an additive chemical law**: rather than relying on soft penalties or rejection sampling, the authors recognise that charge neutrality defines a compact layered finite-state automaton, enabling polynomial-time exact marginals, exact Viterbi MAP decoding, and exact permutation-invariant joint sampling.
- **Unified algorithmic primitive across data curation and generation**: the same automaton dynamic program powers both upstream dataset annotation in CrystaliteOS (extended with element-grouped mixed-valence transitions) and downstream reverse diffusion sampling in OxiGen.
- **Minimal architectural footprint with broad transferability**: modifying MatterGen requires only an additive oxidation-state node embedding and replacing the discrete sampling head at +6.52% runtime cost. This "masked diffusion + automaton exact sampling" recipe transfers directly to other scientific generation tasks governed by discrete conservation laws or regular constraints (e.g., electron counting, stoichiometry, or charged molecular complexes).

## Limitations & Future Work
- **Limits of formal integer oxidation states**: integer oxidation states can be ambiguous or undefined in strongly covalent, charge-delocalised, or complex intermetallic systems; curating MP-20-OS required filtering out 5.9% of MP-20 structures (including 3.7% with no feasible charge-neutral assignment) and assigning zero charge to all metallic alloys.
- **Dependence on predicted pseudo-labels**: OxiGen trains on oxidation states inferred by CrystaliteOS rather than experimental labels; although CrystaliteOS reaches 96.00% crystal accuracy on ICSD, residual labelling errors or biases can propagate into the generator.
- **Incomplete coverage of chemical validity**: charge neutrality alone does not guarantee electronegativity balance (explaining why SMACT Comp. Val. is 90.65% rather than 100%) or consistency between assigned oxidation states and local coordination geometry; moreover, under LeMat-GenBench's strict $E_{\mathrm{hull}} \le 0$ threshold, OxiGen's S.U.N. rate is 0.6%, leaving room to improve ground-state thermodynamic stability.

## Related Work & Insights
- **vs MatterGen / DiffCSP / FlowMM / Crystalite**: these mainstream diffusion and flow-matching crystal generators model only element identities, reaching 78–83% compositional validity while leaning heavily on rare oxidation states; OxiGen reuses MatterGen's continuous backbone yet raises $f_{\mathrm{OS}}$ by 10–17 points and achieves the highest S.U.N. rate.
- **vs Crystal-GFN / CrysVCD / Mastej et al. (2026)**: Crystal-GFN enforces charge neutrality only over composition and lattice without atomic coordinates, CrysVCD decouples formula and structure generation into two models, and Mastej et al. apply chemical filters only as an external RL reward; OxiGen integrates oxidation states and exact charge neutrality inside a single joint structure-composition diffusion model.
- **vs DINGO / Constrained Discrete Diffusion**: whereas DINGO focuses on constrained MAP decoding over finite automata for diffusion language models, OxiGen develops and validates exact unbiased constrained sampling alongside a continuous-time structured NELBO for periodic 3D crystal generation.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly combines explicit oxidation-state species representation with exact finite-state automaton sampling inside a crystal diffusion model.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation covering oxidation-state prediction, 5-seed de novo benchmarks, LeMat-GenBench, ablations, structure-oxidation agreement, and band-gap conditioning.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, rigorous derivations, and transparent reporting of computational overhead and chemical limitations.
- Value: ⭐⭐⭐⭐☆ Low-overhead, drop-in improvement for chemically plausible inverse materials design and a reusable template for constrained discrete diffusion.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Continuous-Time Trajectory Generation from Discrete Observations with Stochasticity](continuous-time_trajectory_generation_from_discrete_observations_with_stochastic.md)
- [\[AAAI 2027\] Q-REM: Hybrid Quantum-Conditioned Physics-Aware Latent Diffusion for Continuous Radio Map Generation](../../AAAI2027/physics/q-rem_hybrid_quantum-conditioned_physics-aware_latent_diffusion_for_continuous_r.md)
- [\[ICLR 2026\] OXtal: An All-Atom Diffusion Model for Organic Crystal Structure Prediction](../../ICLR2026/physics/oxtal_an_all-atom_diffusion_model_for_organic_crystal_structure_prediction.md)
- [\[ICML 2026\] MōLe-Λ: Learning the Coupled-Cluster Response State for Energies, Gradients, and Properties](../../ICML2026/physics/mōle-λ_learning_the_coupled-cluster_response_state_for_energies_gradients_and_pr.md)
- [\[CVPR 2025\] Learning Phase Distortion with Selective State Space Models for Video Turbulence Mitigation](../../CVPR2025/physics/learning_phase_distortion_with_selective_state_space_models_for_video_turbulence.md)

</div>

<!-- RELATED:END -->

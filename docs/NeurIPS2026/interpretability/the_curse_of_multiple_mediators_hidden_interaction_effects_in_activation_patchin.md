---
distinctions: [Spotlight]
date: 2026-10-28
content_hash: ac7c16eed03cdb8f
description: '[NeurIPS 2026][Interpretability][Activation Patching] The gap between
  noising and denoising measures a component''s interaction with its bypass. The
  GPT-2 indirect object identification circuit shows how this interaction affects
  head rankings and circuit faithfulness.'
tags:
- NeurIPS 2026
- Interpretability
- Activation Patching
- Causal Mediation Analysis
- Interaction Effects
- Pure Indirect Effect
- Circuit Faithfulness
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/the_curse_of_multiple_mediators_hidden_interaction_effects_in_activation_patchin/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/the_curse_of_multiple_mediators_hidden_interaction_effects_in_activation_patchin/) for clean math rendering, diagrams, and cross-venue search.

# The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching

**Conference**: NeurIPS 2026  
**arXiv**: [2606.27510](https://arxiv.org/abs/2606.27510)  
**OpenReview**: [https://openreview.net/forum?id=DA12jH1hET](https://openreview.net/forum?id=DA12jH1hET)  
**Code**: [https://github.com/sankaranv/mech-interp-mediation-analysis](https://github.com/sankaranv/mech-interp-mediation-analysis)  
**Area**: Interpretability  
**Keywords**: Activation Patching, Causal Mediation Analysis, Interaction Effects, Pure Indirect Effect, Circuit Faithfulness  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/the_curse_of_multiple_mediators_hidden_interaction_effects_in_activation_patchin/](https://en.papernotes.org/NeurIPS2026/interpretability/the_curse_of_multiple_mediators_hidden_interaction_effects_in_activation_patchin/)  

## TL;DR
The paper proves that the natural indirect effect measured by noising equals the pure indirect effect measured by denoising plus a component–bypass interaction, and shows how that interaction changes component rankings and circuit faithfulness on GPT-2's indirect object identification task.

## Background & Motivation
Activation patching substitutes internal activations to test whether a component affects model behavior. But a low score need not mean the component is unimportant: in GPT-2's indirect object identification (IOI) circuit, some backup name mover heads show their effects only after the primary heads are ablated as a group. Single-head scores also struggle to predict the effect of a group of heads, and circuit faithfulness can change when only the prompt template changes.

The paper revisits the problem through causal mediation analysis. When one head is patched, the residual skip connection and the other heads at that layer still carry information from the original input downstream. The very same head output can therefore have different marginal effects in the two bypass contexts. **Core idea: measure the component effect in both the clean and the corrupted context, and use their difference to measure the interaction with the bypass.**

## Method

### Overall Architecture
Given a clean prompt, a corrupted baseline, and a scalar output metric, the single-component decomposition compares the effect of the same component in two bypass states. Local curvature explains when the gap may be small; the multi-component decomposition separately measures what single-head effects miss in joint patches. Both lines of analysis inform mechanistic diagnostics, rather than forming a training pipeline. The multi-component identity does not depend on the local curvature approximation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Clean prompt and corrupted baseline"] --> B["Single-Component Decomposition<br/>Compare bypass states"]
    B --> C["Local Curvature<br/>Approximate single-head interaction"]
    B --> D["Multi-Component Decomposition<br/>Compare joint and single-head patches"]
    C --> E["Mechanistic Diagnostics<br/>Explain changes in scores"]
    D --> E
```

### Key Designs

**1. Single-Component Decomposition: the same activation change can have different effects in two bypass states**

Let $a$ be the clean input and $a'$ the corrupted baseline. The corresponding outputs of component $M$ are $h,h'$, and the bypass contributions are $r,r'$; let $\Phi(r,h)$ denote the downstream scalar outcome. For an attention head, the bypass includes the residual skip connection and other heads at the same layer; for an MLP, it is the residual that skips the MLP. Denoising restores the clean activation in the corrupted run and measures $\mathrm{PIE}=\Phi(r',h)-\Phi(r',h')$. Noising substitutes the baseline activation in the clean run and subtracts the noised outcome from the clean outcome, giving $\mathrm{NIE}=\Phi(r,h)-\Phi(r,h')$. Both scores are oriented as clean activation minus baseline activation; what changes is which bypass state is held fixed.

The exact identity in Proposition 3.1 is $\mathrm{NIE}=\mathrm{PIE}+\mathrm{INT}$, where $\mathrm{INT}=\Phi(r,h)-\Phi(r,h')-\Phi(r',h)+\Phi(r',h')$. PIE is the path-specific effect with the bypass frozen at baseline. Holding the component at baseline instead and changing only the bypass yields the pure direct effect $\mathrm{PDE}=\Phi(r,h')-\Phi(r',h')$. The total effect is the sum of PIE, PDE, and INT. A bypass does not guarantee nonzero INT, and a nonzero INT changes a score without necessarily changing the ranking across components.

**2. Local Curvature: only the mixed second-order term survives the difference**

Let $z_0=r'+h'$ be the baseline residual, and let $\delta_M=h-h'$ and $\delta_B=r-r'$ be the component and bypass changes. For a twice-differentiable downstream scalar map $\Psi$ and sufficiently small perturbations, Theorem 3.2 uses a Taylor expansion of the four-run contrast. The constant, linear, and single-path quadratic terms cancel.

$$\mathrm{INT}\approx \delta_M^\top\nabla^2\Psi(z_0)\,\delta_B.$$

If either perturbation is zero, the exact contrast is zero. A zero Hessian at the baseline or zero mixed curvature in these two directions (including cancellation of curvature contributions) only guarantees that the second-order term vanishes. If all four residual points lie in a single affine region of the downstream map, that affinity guarantees exact zero INT; crossing piecewise boundaries need not. In Figure 1 (right), interpolating the component activation at fixed bypass perturbation yields near-linear trends in IOI. This is not a global linear law for arbitrary input changes.

**3. Multi-Component Decomposition: isolate the joint effects missed by individual scores**

Let $Y(S)$ be the score on the clean input when the heads in $S$ are simultaneously replaced with baseline activations, and let $Y(\varnothing)$ be the unpatched clean score. Theorem 4.1 exactly decomposes the joint drop $Y(\varnothing)-Y(S)$ into the sum of each head's PIE, the sum of each head's interaction with its bypass (sINT), and cross-component interactions (xINT) for all its subsets of at least two heads. For heads $i,j$, $\mathrm{xINT}(\{i,j\})=Y(\{i\})+Y(\{j\})-Y(\{i,j\})-Y(\varnothing)$: the joint drop minus the two single-head drops. Higher-order terms use the same inclusion–exclusion principle to remove lower-order contributions from subset scores (Möbius inversion).

This identity describes the output drop for the set being noised. Section 4 defines faithfulness instead as the total effect minus the drop from noising components **outside** the circuit, using an output difference rather than a recovery ratio. These should not be read as the same intervention; the faithfulness values below are those reported in Figure 2 and Section 4.

**4. Mechanistic Diagnostics: treat interaction signs as evidence, not labels**

In the independently characterized IOI circuit, negative INT can flag backup compensation: a primary name mover has a smaller marginal effect when the other heads stay clean. Near-zero PIE and positive INT can flag context dependence: a duplicate token head has a substantial output effect only when downstream heads cooperate. Negative PIE with positive INT also occurs for a head that hurts task performance: L10H7 has a less negative effect in the clean context than in the corrupted context. The same positive INT can arise from distinct mechanisms, and negative pairwise xINT only suggests competition, which requires targeted interventions to verify.

### A Worked Example
Consider an IOI prompt such as “Mary and John went to the store, and John handed a drink to …”. The output metric is the logit difference between the correct indirect object and the subject name. The pABC baseline breaks the repetition pattern using nonrepeated names. Averaged over 1000 prompt pairs, L9H9 has PIE $+2.575$ and INT $-2.338$, leaving NIE at $+0.237$. It ranks 1st by PIE but 13th by NIE. Restoring this head in the corrupted context and removing just this head in the clean context answer different questions.

## Key Experimental Results

### Main Results
Section 3 and Figure 1 compare five task and corruption settings across GPT-2 small, Pythia-70M, and Qwen2.5-0.5B. The authors use exact activation patching rather than an attribution-patching approximation. They average NIE and PIE separately over samples for each head, then compute the Spearman correlation between the two head rankings. The table is indexed by task and corruption rather than assigning GPT-2 small's 144 heads or any one model to every setting.

| Task and corruption setting | $\rho(\overline{\mathrm{NIE}},\overline{\mathrm{PIE}})$ | Prompt difference described in the paper |
| :--- | ---: | :--- |
| Subject–verb agreement (SVA) | 0.989 | Singular/plural change in one word |
| Gender Bias | 0.826 | Profession swap |
| IOI, symmetric name swap | 0.919 | Name tokens swapped while structure is preserved |
| IOI, pABC | 0.509 | Repeated-name structure removed |
| Greater Than | 0.517 | More substantially different counterfactual prompt |

Changing the corruption alone within IOI lowers rank agreement from 0.919 to 0.509. The correlation is unitless, not a count or fraction of reordered heads; cross-task comparisons only support a qualitative trend and do not measure activation distance via semantic similarity.

### Ablation & Circuit Analysis
Appendix B uses 1000 IOI prompt pairs with pABC mean ablation in GPT-2 small. The table shows selected heads from the 26 in Table 1, with means and 95% confidence interval half-widths in logit-difference units. Ranks are descending by signed mean across all 144 model heads.

| Head | Functional group | PIE ± CI | PIE rank | NIE ± CI | NIE rank | INT ± CI |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| L9H9 | Name mover (NMH) | +2.575 ± 0.073 | 1 | +0.237 ± 0.037 | 13 | −2.338 ± 0.068 |
| L9H6 | Name mover (NMH) | +1.085 ± 0.058 | 2 | −0.518 ± 0.027 | 142 | −1.603 ± 0.067 |
| L10H0 | Name mover (NMH) | +0.821 ± 0.065 | 3 | +0.359 ± 0.032 | 10 | −0.462 ± 0.042 |
| L10H10 | Backup name mover (BNMH) | +0.481 ± 0.031 | 4 | +0.133 ± 0.016 | 17 | −0.348 ± 0.023 |
| L9H0 | Backup name mover (BNMH) | +0.076 ± 0.013 | 12 | −0.034 ± 0.008 | 116 | −0.110 ± 0.012 |
| L8H6 | S-inhibition (S-Inh) | −0.021 ± 0.020 | 133 | +1.177 ± 0.058 | 1 | +1.198 ± 0.062 |
| L3H0 | Duplicate token (DTH) | +0.000 ± 0.009 | 63 | +0.601 ± 0.019 | 5 | +0.600 ± 0.020 |
| L5H5 | Induction | +0.020 ± 0.016 | 19 | +1.057 ± 0.033 | 2 | +1.037 ± 0.036 |
| L4H11 | Previous token (PTH) | +0.001 ± 0.003 | 62 | +0.257 ± 0.023 | 12 | +0.257 ± 0.022 |
| L10H7 | Negative name mover (NNMH) | −1.614 ± 0.064 | 144 | −1.301 ± 0.055 | 144 | +0.313 ± 0.028 |

- **Pairwise ablations do not stand in for group ablations.** In Table 2, the largest pairwise interaction magnitude between L9H9 and any backup head is $0.165$, just $7.1\%$ of L9H9's single-head INT magnitude. L11H9's interaction with the full primary group is $-0.065$, 3.8 times its pairwise value of $-0.017$ in magnitude. All eight xINTs between the two negative name mover heads and four S-inhibition heads in Table 3 are negative; for example, L10H7 with L8H6 and L8H10 gives $-0.606\pm0.028$ and $-0.480\pm0.029$, respectively. These results support the competition hypothesis but do not establish it on their own.
- **Faithfulness is not the linear sum of pure effects.** Under pABC, Section 4 reports mean faithfulness of $1.523$, about a quarter of the mean sum of single-head PIEs ($+5.775$). The mean summed cross-interaction is $-4.045$, accounting numerically for most of the gap. Across prompt pairs, the standard deviations of the summed PIE, sINT, and xINT are $2.21$, $2.69$, and $3.07$, respectively, in logit-difference units; these are not additive contributions to the variance of the total. The reported differences between templates are $+3.098$ for summed xINT and $-1.116$ for summed sINT; the paragraph does not explicitly define the subtraction order. Figure 2 does show greater dispersion for BABA than for ABBA.

### Key Findings
- **Switching single-head rankings changes what gets missed.** Seven of the eight backup heads are in the PIE top 26; their NIE ranks range from 11 to 116. Not all drop out of the top 26 or have negative INT (L9H7 has $+0.186$). Of the six induction, duplicate token, and previous token heads listed in Section 5.2 as ranking in the NIE top 12, only L5H5 stays in the PIE top 26 (rank 19).
- **Synthetic benchmark results have a boundary.** The paper uses piecewise-affine Tracr-compiled models to illustrate when local interaction can be small. This does not extend to arbitrary patches crossing affine regions or guarantee the same interaction structure in trained models.

## Highlights & Insights
- **Comparing the two scores is more useful than picking just one.** Under a fixed corruption protocol, the gap identifies heads whose effects are most context-dependent; comparing pairwise and group interventions then shows how much individual measurements say about group behavior.

## Limitations & Future Work
- **A full decomposition requires exponentially many subset interventions.** Subtracting the sum of individual effects from the joint effect gives the aggregate cross-interaction, but cannot localize each higher-order term. Pairwise ablations alone are not guaranteed to suffice.
- **Functional interpretation depends on the baseline and prior validation.** The pABC and symmetric name-swap baselines preserve different information, and IOI head groups come from earlier independent experiments. For more distributed mechanisms, the INT sign is not a functional label. Constraining search using functional groups is a research direction, not a validated general replacement in this paper.

## Related Work & Insights
- **vs. Standard Activation Patching and Causal Tracing (Vig et al., 2020; Meng et al., 2022; Geiger et al., 2021)**: The paper distinguishes effects measured under clean and corrupted bypasses; residual bypasses supply a structural condition that makes interaction possible.
- **vs. AND/OR Circuit Explanations (Heimersheim & Nanda, 2024)**: The mixed difference quantifies noising–denoising asymmetry, and the same sign can arise from different mechanisms.
- **vs. Automated Circuit Discovery (Conmy et al., 2023; Syed et al., 2024)**: The IOI case gives concrete examples of what single-component rankings miss, not a proof against all greedy circuit search algorithms.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Uses causal mediation and interaction effects to re-examine Transformer activation patching.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 3 models and 5 task–corruption settings, with detailed analysis of the 26 IOI circuit heads and selected interactions.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, elegant mathematical proofs, and insightful geometric explanations.
- Value: ⭐⭐⭐⭐⭐ Foundational contribution to mechanistic interpretability that resets the community's understanding of its primary measurement instrument.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] PatchBench: Measuring Collateral Damage in Activation Patching](https://en.papernotes.org/NeurIPS2026/interpretability/patchbench_measuring_collateral_damage_in_activation_patching/)
- [\[NeurIPS 2026\] Are Stated Reasoning Steps Causally Load-Bearing? Activation Patching Says Less Often Than Text Editing Does](https://en.papernotes.org/NeurIPS2026/interpretability/are_stated_reasoning_steps_causally_load_bearing/)
- [\[NeurIPS 2026\] Kernelized Activation Steering](https://en.papernotes.org/NeurIPS2026/interpretability/kernelized_activation_steering/)
- [\[ICLR 2026\] PolySHAP: Extending KernelSHAP with Interaction-Informed Polynomial Regression](../../ICLR2026/interpretability/polyshap_extending_kernelshap_with_interaction-informed_polynomial_regression.md)
- [\[ACL 2025\] Separating Tongue from Thought: Activation Patching Reveals Language-Agnostic Concept Representations in Transformers](../../ACL2025/interpretability/separating_tongue_from_thought_activation_patching_reveals_language-agnostic_con.md)

</div>

<!-- RELATED:END -->

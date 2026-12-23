---
title: >-
  [Paper Note] Rethinking Parameter Portability in Heterogeneous Model Transfer
description: >-
  [AAAI 2027 (acceptance reported in the author-version footnote; not independently verified)][heterogeneous model transfer] The paper separates recovery from parameters, auxiliary information, and both, then audits six routes using matched replacements: the correct source beats a near-task wrong source by only 0.19 macro F1 points in the primary audit, although some activation and teacher-behavior routes do depend on a task-matched source.
tags:
  - "AAAI 2027 (acceptance reported in the author-version footnote; not independently verified)"
  - "heterogeneous model transfer"
  - "parameter portability"
  - "conditional recovery"
  - "activation correspondence"
  - "matched attribution"
content_hash: 671ae7d610a5cacd
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/others/rethinking_parameter_portability_in_heterogeneous_model_transfer/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/others/rethinking_parameter_portability_in_heterogeneous_model_transfer/) for clean math rendering, diagrams, and cross-venue search.

# Rethinking Parameter Portability in Heterogeneous Model Transfer

**Conference**: AAAI 2027 (acceptance reported in the author-version footnote; not independently verified)  
**arXiv**: [2612.06865](https://arxiv.org/abs/2612.06865)  
**Area**: Others  
**Keywords**: heterogeneous model transfer, parameter portability, conditional recovery, activation correspondence, matched attribution  
**Web**: [https://en.papernotes.org/AAAI2027/others/rethinking_parameter_portability_in_heterogeneous_model_transfer/](https://en.papernotes.org/AAAI2027/others/rethinking_parameter_portability_in_heterogeneous_model_transfer/)  

## TL;DR

The paper separates recovery from parameters, auxiliary information, and both, then audits six routes using matched replacements: the correct source beats a near-task wrong source by only 0.19 macro F1 points in the primary audit, although some activation and teacher-behavior routes do depend on a task-matched source.

## Background & Motivation

Homogeneous models share parameter coordinates, so updates trained on a common base can often be added directly. Across different bases or architectures, those coordinates are no longer directly comparable. Transfer routes may rely on activation alignment, re-basin mappings, or recipient-side constructors. A higher endpoint score does not then establish portability: the recipient may relearn the task from target examples or receive supervision from source predictions rather than from the static update.

A before-and-after score comparison cannot distinguish these possibilities. Substituting random weights is also insufficient: it changes task content and can disrupt the scales and structures the route expects. A more focused counterfactual is an adapter with the same structure that works on a different task. For paired activations, another option is to keep the activation samples themselves and change only their correspondence.

**Core idea: specify which information carriers the route can see, then test separately whether static parameters suffice, whether auxiliary information can bypass them, and whether the fixed route benefits from the correct source content.**

## Method

### Overall Architecture

The paper does not train a universal cross-architecture mapper. It first uses **carrier-conditional recovery** to define the sufficiency of parameters and auxiliary information, then characterizes invisible task directions in a linear setting. Next, **activation correspondence analysis** asks what a P1 route can recover. The empirical **matched-source audit** fixes an existing route, compares the recipient baseline with correct and matched wrong sources, and adds a source-free control where applicable. The diagram depicts only the audit procedure: the intervention occurs during transfer, and scores are obtained by subsequent evaluation under the same protocol.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Fixed route and protocol"] --> B["Matched-source audit"]
    B --> C["Recipient baseline"]
    B --> D["Correct and wrong sources"]
    B -->|If recipient optimization is used| E["Source-free or default initialization"]
    C --> F["Same evaluator"]
    D --> F
    E --> F
    F --> G["Paired score contrasts and intervals"]
```

### Key Designs

**1. Carrier-conditional recovery: pose portability as an identifiability question**

Put the recipient, architecture, and protocol in a common context $C$. Let $S$ denote the source parameters, $Z_r$ the route's auxiliary information, and $B_t$ the required recipient behavior. Compare $(C,S)$, $(C,Z_r)$, and $(C,S,Z_r)$ over a task family specified in advance. For each observation, group settings with the same observation value into a fiber. A decoder must give one answer for all settings in a fiber. The optimal worst-case risk chooses the answer that minimizes the maximum behavior error within each fiber, then takes the error of the hardest fiber. If two indistinguishable settings require different behaviors, the triangle inequality forces an error of at least half the distance between those behaviors on at least one setting.

Joint observations refine those groups, so the joint risk is no greater than either marginal risk. Zero parameter risk means the parameters alone suffice. Zero joint risk with positive parameter risk means assistance enables recovery; zero joint risk with positive auxiliary-information risk means the source cannot be bypassed. Both can hold. Zero auxiliary-information risk permits an exact decoder that ignores the parameters, whereas positive joint risk means the route itself is insufficient. Subtracting joint risk from auxiliary-information risk measures the conditional value of the parameters, but a zero value only means the worst-case error did not decrease; other fibers can still benefit. Appendix S3 notes that if parameters happen to identify each setting in a finite sample, even a lookup table can meet the exact recovery definition without establishing stability or generalization.

In the linear setting, $A_s$, $Z$, and $A_t$ map a common latent task direction to the source signal, auxiliary signal, and target effect, respectively. Equation (5) gives the optimal joint-observation error:

$$
\epsilon^\star_{S,Z}=\left\|A_tP_{\ker A_s\cap\ker Z}\right\|_{\mathrm{op}}.
$$

Here $P$ is a projection. Changes in the intersection of the two kernels affect neither available signal and cannot be recovered; a pseudoinverse decoder attains the bound by using the visible component. The same applies to multiple donors: observing the same blind spots twice does not shrink them, and even a smaller blind spot reduces worst-case risk only if it lowers the largest remaining target residual. The equality assumes finite-dimensional spaces and unrestricted linear decoders, not that any particular transfer algorithm attains it.

**2. Activation correspondence analysis: measure how mispairing obscures shared signal**

A dynamic route can see input-conditioned activations, but when the rows no longer correspond, estimated shared directions can be dominated by noise. The model generates both sets of activations from shared latent features plus noise, with the source rows permuted independently of the data by a fixed permutation. If exactly $m$ of $n$ pairs remain matched, the expected centered cross-covariance is the true cross-signal multiplied by $\alpha_{m,n}=(m-1)/(n-1)$, not simply $m/n$. Centering removes the constant direction: the first-order expectation vanishes at $m=1$, and the factor is slightly negative at $m=0$. Spectral estimation compares the attenuated singular-value gap with covariance estimation error. Only when the gap dominates does the theorem control the angle errors for both leading subspaces.

Theorem 3 asks whether a better estimator could avoid this bottleneck. It specializes to centered Gaussian observations, a rank-one cross-signal, and a hidden permutation whose mismatched rows form one cycle. With $N=n-1$ and signal strength $\gamma$, the lower bound accounts for both the surviving first-order signal $N\alpha_{m,n}^2\gamma^2$ and the higher-order rematching information term $n\gamma^4$. The bounds match when the first-order signal is of the order of the total endpoint dimension, provided the higher-order term is sufficiently small relative to that dimension and the dimension is at most of the order of the effective sample size. Recovery identifies subspaces rather than a unique basis. Converting subspace angle into local target-function approximation error also requires a known isometric embedding.

**3. Matched-source audit: separate route gain from the correct-source advantage**

With the recipient, data, optimization, and evaluation fixed, the audit replaces the correct source with an independently trained wrong-task source that passes an own-task validity check.

The correct-source score minus the recipient baseline measures whether the complete route helps; the correct-source score minus the wrong-source score measures whether this fixed route benefits from task-matched source content. The wrong source is matched by model family, architecture, adapted modules, and LoRA rank or task-vector structure. A source-free route shows what the recipient can do without the source, but it does not provide the task-identity counterfactual. Comparisons between initializations or between a static map and a geometric null are reported separately, not as correct-minus-wrong-source effects.

P0 permits only static objects; P1 adds calibration inputs or paired activations; P2 adds source model behavior; P3 adds target examples or labels. These levels describe information access, not recipient compute: Dynamic-F is P1 but still trains a target LoRA. The authors also verify the loaded objects, parsing, and prediction diversity. Depending on the experiment, they estimate uncertainty using paired training seeds or paired test items at fixed endpoints. The latter cannot establish stability across training seeds.

### A Worked Example

In the HeteroFusion NYT experiment, the recipient is Llama. The near-task replacement for the correct source is a same-family, same-rank Qwen LoRA trained on CoNLL04. With target replay, constructor, and optimizer held fixed, the correct source scores 74.22 and the near-task source 73.72. This difference of roughly half an F1 point is the source-identity comparison. A separately trained source-free constructor scores 72.15, while the separately trained target baseline scores 60.81. Their difference is a recipe contrast, not an independent contribution that can be subtracted from the full route gain.

## Key Experimental Results

### Main Results

F1 and accuracy differences are in points. Brackets give 95% intervals at the precision reported in the paper. An omitted interval does not imply no uncertainty. Metrics and contrasts differ across routes and should not be pooled.

| Route and task | Comparison | Result | Source |
|---|---|---:|---|
| HeteroFusion, four Qwen→Llama tasks | Correct minus near-task source, macro F1 | +0.19 [−1.67, 2.05] | Text after Table 2, interval across task means |
| HeteroFusion, same four tasks | Correct minus target baseline, macro F1 | +12.86 | Text after Table 2, full route gain |
| LoRASuite, GSM8K / SVAMP | Transformed minus default initialization with the same target lightweight fine-tuning, primary accuracy | +1.22 [−0.19, 2.68] | Table 3 and text, fixed-endpoint decomposition |
| TransFusion, DTD | Correct DTD vector minus wrong EuroSAT vector, top-1 accuracy | −0.05 [−0.96, 0.85] | Table 3 and text, static P0 |
| Dynamic-F, Qwen→Llama CoNLL04 | Correct pairing minus sample shuffle, F1 | +11.82 [3.61, 20.03] | Table 5, paired training seeds |
| Trans-LoRA, NYT | Correct minus wrong teacher, F1 | +36.10 | Richer-carriers subsection, fixed P2 endpoint |

### Ablation Study

This table summarizes budget, static-null, and correspondence interventions. They are not module removals from a single model.

| Analysis | Comparison | Observed result | Source |
|---|---|---|---|
| NYT source-free constructor | Replay count 0 → 300 | F1 rises from 1.01 to 71.90, a gain of 70.89 points | Figure 3(a,b), separate runs from Table 2 |
| NYT correct minus wrong source | Four positive replay budgets | −2.03, −0.94, −0.10, +0.03 F1; all paired intervals cross zero | Figure 3(a,b) and text |
| CoNLL04 static probes | Recipient / Base-SVD / learned update map / random core | F1 of 2.10 / 1.90 / 6.27 / 2.71 | Table 4, local endpoint |
| CoNLL04 pairing fraction | Fraction 0 → 1, same activation multiset | F1 rises from 5.44 to 21.95, paired contrast +16.51 [8.01, 25.01] | Figure 3(c,d) |
| FabNER, Qwen→Llama | Correct pairing minus no source | −21.15 [−22.33, −19.97] F1 | Table 5 |

### Key Findings

- In the primary four-task HeteroFusion Qwen→Llama audit, the full route gains 12.86 macro F1 points over the target baseline, but the correct source beats the near-task wrong source by just 0.19 points.
- A separate five-seed cohort reports a correct-minus-near-task difference of −0.12 F1, with a 95% interval of [−1.62, 1.39]. The prespecified ±2 F1 equivalence margin applies to that cohort and the tasks tested.
- The positive P1 result does not generalize across settings. CoNLL04 benefits from correspondence in the pairing intervention, whereas FabNER deteriorates. The P2 teacher advantage supports the value of teacher behavior, not parameter portability.
- The learned static update map reaches a Frobenius cosine of 0.0026 on a held-out pair, above its statistic-matched random floor, yet scores only 6.27 F1. The geometric signal alone is not strong functional evidence.

## Highlights & Insights

- The audit distinguishes having a source from having the correct source by keeping its structure fixed and changing its task identity. This is a more direct attribution control than a random matrix because the route still receives a trained, functional object.
- Shuffling pairs while retaining the activation multiset avoids changing the marginal activation distributions. The F1 curve demonstrates dependence on correspondence in this setting but does not measure the theoretical singular gap, subspace risk, or minimax threshold.
- A model merging audit can state the information level first and then report full-route gains, task-match gains, and a strong source-free control separately. This avoids mistaking target-side reconstruction for static parameter transport.

## Limitations & Future Work

- The audited endpoints, tasks, and donors cover six routes but remain limited. A near-task source may share useful capabilities; a small source-identity contrast does not rule out effects for other donors or imply zero optimal recovery risk.
- HeteroFusion's source-free constructor and target baseline differ in parameter count and update budget, so their descriptive recipe gap is not an additive component. A stricter follow-up could match parameter count, updates, and replay across more tasks.
- The matching threshold for Gaussian hidden cycles is limited to weak signal. Neural activations can be dependent and anisotropic; the local-function result also needs an isometric embedding, and F1 is affected by discrete decoding and parsing.
- A fixed-route audit cannot estimate the ideal recovery risks. A follow-up could measure score differences across retraining, held-out activation spectral gaps, and subspace stability separately instead of using one F1 curve as a proxy for all three.

## Related Work & Insights

- **vs Task Arithmetic (Ilharco et al.)**: Task arithmetic reuses weight differences in compatible coordinates. This paper asks whether gains can still be attributed to weight differences when coordinates are incompatible and the route admits extra information.
- **vs APPEAL (Liu et al.)**: APPEAL finds that task identity or trained values can matter little in homogeneous LoRA reuse. This work extends that question to heterogeneous routes with alignment, source behavior, or target replay.
- **vs regression with unknown correspondence**: Related methods try to infer correspondence from global structure. This paper does not seek a unique permutation; it asks when principal directions can be recovered in a specific hidden-cycle model.

## Rating

- Novelty: 4/5; connects a single attribution question to identifiability, spectral estimation, and matched interventions.
- Experimental Thoroughness: 4/5; covers six routes and failure cases, but not every route has direct replacements or multi-seed replications.
- Writing Quality: 4/5; distinguishes the estimands, though some prose contrasts cannot be recomputed exactly from rounded endpoint scores.
- Value: 4/5; provides controls that can be reused in other model transfer studies.

---
title: >-
  [Paper Note] Calibrate What You SHIP: Post-Selection Risk Control for Verifier-Guided Text-to-Image Generation
description: >-
  [AAAI 2027][Image Generation][Post-selection calibration] SHIP calibrates the outputs of a complete text-to-image release policy; a fixed-grid certified setting achieves 37.0% test coverage and 0.101 mean test loss among released images.
tags:
  - AAAI 2027
  - Image Generation
  - Text-to-image
  - Post-selection calibration
  - Risk control
content_hash: 72251a950f18499a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/image_generation/calibrate_what_you_ship_post-selection_risk_control_for_verifier-guided_text-to-/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/image_generation/calibrate_what_you_ship_post-selection_risk_control_for_verifier-guided_text-to-/) for clean math rendering, diagrams, and cross-venue search.

# Calibrate What You SHIP: Post-Selection Risk Control for Verifier-Guided Text-to-Image Generation

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2608.21748](https://arxiv.org/abs/2608.21748)  
**Code**: [https://github.com/xuanhuayin/SHIP](https://github.com/xuanhuayin/SHIP)  
**Area**: Image Generation  
**Keywords**: text-to-image, post-selection calibration, sequential stopping, risk control  
**Web**: [https://en.papernotes.org/AAAI2027/image_generation/calibrate_what_you_ship_post-selection_risk_control_for_verifier-guided_text-to-/](https://en.papernotes.org/AAAI2027/image_generation/calibrate_what_you_ship_post-selection_risk_control_for_verifier-guided_text-to-/)  

## TL;DR

SHIP calibrates the images a text-to-image system actually releases after search; on GenEval2 with FLUX.1-dev, a fixed-grid certified setting serves 37.0% of test prompts with a mean target loss of 0.101 among released images, against a budget of 0.30.

## Background & Motivation

Text-to-image (T2I) systems can sample several times, use a vision-language model (VLM) to check counts, attributes, and relations, and then release an image. Extra inference-time compute changes not only the image but also who receives one. A difficult prompt may rarely produce a candidate that passes the verifier, yet with enough attempts it can be served nearly as often as an easy prompt. If the verifier tends to miss a particular error on that difficult prompt, the added releases need not be reliable.

Candidate-level calibration breaks for reasons beyond dependence between images from the same prompt. Even with one candidate per calibration prompt, the frequency of difficult prompts among passing candidates need not match their share among served requests. Conversely, two search rules may serve exactly the same prompts but return different images: the first to pass versus the best-scoring candidate across the entire budget. **Core Idea**: run the complete release policy on calibration prompts, then score what it actually releases with an offline judge that does not take part in online decisions.

## Method

### Overall Architecture

Atomic Verification turns prompt requirements into online candidate risks and defines the offline target loss. Offline, Full-Policy Evaluation runs or faithfully replays each threshold on a prespecified grid, and Simultaneous Risk Certification selects a deployable threshold. Online, First-Pass Release runs the same decision rule with only the online selector; it abstains if no candidate passes within budget.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    P["Prompts and generator"] --> A["Atomic Verification"]
    A -->|Offline| B["Full-Policy Evaluation"]
    B --> C["Simultaneous Risk Certification"]
    A -->|Online selector| D["First-Pass Release"]
    C -->|Fixed threshold| D
    D --> E["One image or abstention"]
```

### Key Designs

**1. Atomic Verification: Separate the search signal from the loss being controlled**

The prompt is decomposed into yes/no questions about object existence, counts, attribute binding, spatial relations, and actions. Taking the VLM's probability of a positive answer rather than a hard decision preserves the strength of the judgment. Soft-TIFA-GM defines the risk or loss as one minus the geometric mean of the positive-answer probabilities. A very low score pulls the geometric mean down, but this remains an aggregate measure rather than the worst individual atom loss.

By default, Qwen2.5-VL-7B-Instruct is the online selector and Qwen3-VL-8B-Instruct is the offline target judge. They check the same atomic requirements, but only selector feedback can affect search. A separate judge keeps the selector from certifying its own search results without assuming the two models make independent errors.

**2. Full-Policy Evaluation: Use a prompt and its rollout as one observation**

SHIP runs or faithfully replays the deployment policy for each calibration prompt and counts only the target loss of the image actually released at each threshold. Coverage is the probability of releasing an image; released-output risk $R_\pi(\tau)$ is the mean target loss conditional on release. Abstention is not a zero-loss sample: assigning it zero and averaging over all prompts would mix coverage into the risk definition.

Proposition 1 splits the mismatch into two components. Candidate risk weights prompts by the probability that a single image passes, whereas policy risk weights them by the probability that they are ultimately served. After changing those weights, the average loss of passing candidates must also be replaced with the average loss of the image actually released. The first change alone can invalidate candidate-level control: easy prompts always pass and incur zero loss; difficult prompts always incur loss one but occasionally pass. Single-candidate risk can be set exactly at the budget, yet as independent attempts accumulate, nearly every difficult prompt is served and released risk approaches the overall share of difficult prompts.

Replay is valid only if the cache captures what the threshold can change. One ordered cache can replay every first-pass threshold for a fixed stream. Even internally adaptive search may be reusable if the threshold is applied only after search ends. If a threshold affects rewriting, refinement, or the choice of the next candidate, a cache missing those counterfactual branches is insufficient. The system must run the full policy for each threshold, or use independent design prompts to choose one policy and test only that frozen policy on validation prompts.

**3. Simultaneous Risk Certification: Account for threshold selection**

Let $n_\tau$ be the calibration release count at the threshold and $\widehat R_\pi(\tau)$ the average target loss of those images. Allocate the failure probability $\delta$ across a prespecified finite grid $\mathcal T$ and, for $n_\tau>0$, compute:

$$
U(\tau)=\widehat R_\pi(\tau)+\sqrt{\frac{\log(|\mathcal T|/\delta)}{2n_\tau}}.
$$

For a fixed threshold, conditioning on which prompts receive an image leaves independent draws of bounded losses from the release-conditional distribution, provided prompts and deployment rollouts are i.i.d. Hoeffding's inequality controls error at one threshold; a union bound makes all grid bounds simultaneously valid without requiring independent replays across thresholds. SHIP returns the largest threshold whose bound is within budget, excludes thresholds with no releases, and abstains globally if none is feasible. The largest feasible threshold is the most permissive rule only when acceptance sets are nested; this is not a coverage-maximization result for arbitrary adaptive policies.

**4. First-Pass Release: The threshold determines both when to stop and what to release**

At deployment, the system generates and verifies candidates in order, releases the first image whose online risk does not exceed the threshold, and stops without releasing if it runs out of attempts. This is not a gate on the best image after all candidates are generated. Loosening the threshold may release an earlier image even for a prompt that would have been served anyway. Calibration must therefore use the first passing image, not the average passing score or the best candidate seen at the end.

### A Worked Example

For illustration only, suppose the ordered online risks for three candidates are 0.34, 0.22, and 0.12. At a threshold of 0.25, the second image is released. Tightening the threshold to 0.15 means the policy must generate the third image before releasing it. With a budget of only two candidates, the stricter policy abstains. The threshold therefore changes more than coverage, and the target loss of the third image cannot be attributed to a deployment policy that stops at the second.

## Key Experimental Results

### Main Results

The main GenEval2 setup uses disjoint sets of 400 calibration and 400 test prompts, a risk budget of $\alpha=0.30$, and a calibration failure probability of $\delta=0.10$. All rows below use FLUX.1-dev and sequential first-pass release with $N=16$. Coverage and target loss are test measurements; only the last row has simultaneous certification.

| Calibration design | Threshold | Test coverage | Test released-output risk | Statistical status |
|---|---:|---:|---:|---|
| Pool all candidates | 0.450 | 0.573 | 0.310 | Empirical baseline that ignores within-prompt dependence |
| One fixed candidate per prompt | 0.322 | 0.473 | 0.196 | Removes pseudoreplication but calibrates the wrong output |
| SHIP full-policy replay | 0.244 | 0.438 | 0.162 | Pointwise scan; no simultaneous certificate |
| SHIP fixed grid | 0.130 | 0.370 | 0.101 | Simultaneous certificate across 201 prespecified thresholds |

Sources: main-text Table 1 and §4.4, and appendix Table 5. The certified row releases 138 calibration images; adding the Hoeffding radius of 0.1660 to their mean loss of 0.1276 yields an upper bound of 0.2936, distinct from the test risk of 0.101. At the same pooled-candidate threshold, appendix Table 5 reports a candidate-calibration bound of 0.300, whereas main-text Table 1 reports a pointwise deployed-policy bound of 0.420. The two bounds evaluate different objects.

### Ablation Study

The decomposition below is from appendix Table 4; no model is retrained. With the pooled baseline threshold fixed at $N=16$, the analysis first replaces the prompt weights and then substitutes the image chosen for each served prompt. Both differences are on the target-loss scale.

| Release policy | Candidate risk | Prompt weights only | Final released-output risk | Prompt reweighting difference | Within-prompt selection difference |
|---|---:|---:|---:|---:|---:|
| Sequential first-pass | 0.211 | 0.319 | 0.310 | +0.108 | −0.009 |
| Best-of-16 | 0.211 | 0.319 | 0.225 | +0.108 | −0.094 |

### Key Findings

- On the same GenEval2 split with FLUX.1-dev, sequential released-output risk is 0.196 with one calibration candidate per prompt and 0.162 with a pointwise scan over full-policy replays. The paired difference is −0.034, with a 95% interval of [−0.055, −0.014]. The pooled baseline's 0.310 estimate, by contrast, has an interval of [0.267, 0.355] that straddles the budget; it does not establish a statistically resolved crossing.
- At the fixed pooled threshold, prompt reweighting explains most of the sequential mismatch. First-pass release uses fewer generations than Best-of-16 on the same 187 test prompts (10.29 versus 16 per prompt), but has higher risk (0.197 versus 0.145). The compute saving is not a quality improvement at matched service.
- Empirical policy calibration also brings the pointwise upper bounds for Flash-BoN, RAISE, and history-dependent rewriting to 0.299 or lower; the main text does not claim simultaneous certification from those runs. In the blinded human audit, the fraction of released images with any failure falls from 0.380 to 0.280 with sequential SHIP, alongside lower coverage. This corroborates the result without certifying human risk.

## Highlights & Insights

- What needs calibration is not a verifier score but the release distribution that the score produces through search and stopping. This explains why fixing pseudoreplication is insufficient: correcting the observation unit does not automatically correct the estimand.
- Whether one rollout supports another threshold is a property of the execution, not of dataset size. Before deployment, identify which state transitions depend on the threshold to determine whether offline replay evaluates the same rule.
- Search sets the attainable quality and cost; SHIP determines which operating points have evidence for release under the budget. A comparison should report coverage, conditional risk, and actual inference cost rather than looking only at successfully released images.

## Limitations & Future Work

- The certificate concerns mean machine target loss under the deployment distribution, not every image, human preference, or every prompt subgroup. Under the global threshold, prompts with 9–10 requirements have 0.05 coverage and 0.398 released-output risk (five images). A global average can hide this disparity.
- The original certificate does not carry over under distribution shift: the GenAI-Bench transfer without recalibration on SD3 Medium reaches a risk estimate of 0.303. One remedy is to collect prompts from the new deployment and recalibrate, while reporting service rates for difficult prompt groups separately.
- Threshold-dependent rollouts increase offline cost, and simultaneous bounds can be conservative when few prompts are served. Independent design data can narrow the set of policies to validate, and tighter valid bounds can be compared without changing the risk estimand.

## Related Work & Insights

- **vs Learn-then-Test**: Learn-then-Test supplies a multiple-testing framework for finite sets of candidate rules. SHIP reuses it rather than introducing a concentration inequality, and identifies the T2I policy output to which it should be applied.
- **vs TIFA / DSG**: These methods break prompt following into fine-grained questions. SHIP uses similar scores for separate online decisions and offline losses, then evaluates the risk of images released after search.
- **vs BOKBO**: Executing or rejecting the best action after search differs from stopping early and releasing the image available at that point. With early stopping, a different threshold can change the image being evaluated.

## Rating

- Novelty: 4/5 — Clear analysis of the candidate-to-release mismatch; the statistical tools themselves are established.
- Experimental Thoroughness: 4/5 — Multiple policies, generators, and a human audit, but simultaneous certification is concentrated on sequential release and a restricted post-search gate.
- Writing Quality: 4/5 — The risk estimand and proof scope are clear, though the tables require care to distinguish pointwise and simultaneous bounds.
- Value: 4/5 — Provides a verifiable release criterion for deployment and makes its coverage cost explicit.

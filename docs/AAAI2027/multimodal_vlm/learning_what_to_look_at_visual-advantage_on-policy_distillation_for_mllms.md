---
title: >-
  [Paper Note] Learning What to Look At: Visual-Advantage On-Policy Distillation for MLLMs
description: >-
  [AAAI 2027][Multimodal VLM][On-policy distillation] VA-OPD contrasts a crop with pure noise to improve visual question answering without adding an inference branch.
tags:
  - AAAI 2027
  - Multimodal VLM
  - On-policy distillation
  - Visual grounding
  - Fine-grained perception
content_hash: c58f573617959721
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/multimodal_vlm/learning_what_to_look_at_visual-advantage_on-policy_distillation_for_mllms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/multimodal_vlm/learning_what_to_look_at_visual-advantage_on-policy_distillation_for_mllms/) for clean math rendering, diagrams, and cross-venue search.

# Learning What to Look At: Visual-Advantage On-Policy Distillation for MLLMs

**Conference**: AAAI 2027 (acceptance self-reported by the authors, not officially verified)  
**arXiv**: [2612.08163](https://arxiv.org/abs/2612.08163)  
**Area**: Multimodal VLM  
**Keywords**: on-policy distillation, visual advantage, visual grounding, language priors, fine-grained perception  
**Web**: [https://en.papernotes.org/AAAI2027/multimodal_vlm/learning_what_to_look_at_visual-advantage_on-policy_distillation_for_mllms/](https://en.papernotes.org/AAAI2027/multimodal_vlm/learning_what_to_look_at_visual-advantage_on-policy_distillation_for_mllms/)  

## TL;DR

VA-OPD scores candidate tokens from the same generation prefix using an evidence crop and pure noise, strengthens image-supported candidates in the distillation target, and improves mean visual question answering accuracy at two model scales without adding a visual branch at inference time.

## Background & Motivation

A fluent explanation about small text, a color, or a spatial relation does not establish that the model saw the detail. Visual encoding may compress it away, while the generator can readily supply a common answer from the question and preceding text. Vision-OPD addresses the teacher's limited access to detail by giving it an evidence crop while the student sees the full image. It also provides token-level supervision on the student's own prefixes rather than requiring it to follow a prerecorded correct trajectory.

Cropping changes what the teacher can see, but not necessarily why it scores each token highly. The teacher may prefer a fluent connective or guess the same color even without the local evidence. Directly distilling the teacher distribution mixes those scores with genuinely image-dependent decisions. Suppressing language priors indiscriminately, however, would undermine the structure of the response.

**Core Idea**: Compare the same teacher's predictions with and without visual evidence on the same prefix, then favor the candidates that gain support from the image and are already plausible in the informative view.

## Method

### Overall Architecture

During training, the student samples responses conditioned on the full image and question and supplies its candidates at each position. Two-view scoring produces two sets of teacher scores at the same prefix; gated tilting translates the differences into a target distribution; on-policy matching updates the student and then its exponential moving average teacher. At inference time, only the trained student reads the full image and question and generates a response or option autoregressively, with no region search or teacher branch.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Full image and question"] --> B["Student rollout and candidates"]
    B --> C["Two-View Scoring"]
    C --> D["Gated Tilting"]
    D -->|Training target| E["On-Policy Matching"]
    B -->|Student distribution| E
    E --> F["Trained student"]
    F -.->|Inference: full image and question| G["Text response or option"]
```

### Key Designs

**1. Two-View Scoring: hold the prefix fixed and change only the teacher's visual evidence**

The student generates from the full image. The teacher does not write a separate reference response; it scores the prefixes the student actually visited. Its parameters are an exponential moving average (EMA) of the student's, not those of a separately trained larger model. One view uses the evidence crop supplied by Vision-OPD. The other preserves the question, prefix, and visual token layout but applies forward-diffusion noise to the preprocessed pixel tensor. All reported training runs use $\bar\alpha=0$, so pure Gaussian noise replaces the pixel content in the corrupted view.

For fixed position $t$ and candidate token $w$, the visual advantage $a_t(w)=\ell_t(v^+)(w)-\ell_t(v^-)(w)$ is the teacher's logit under the informative view minus the one under the noise view. Subtracting the respective softmax normalization constants gives the log ratio of the two conditional probabilities; all candidates at that position differ from the logit-based contrast by the same constant. It cancels when renormalizing over gated-in candidates (appendix Lemma 1). The contrast measures how the teacher responds to image content, not a directly observed causal attribution: noise and real crops come from different distributions, and the unchanged student prefix may already contain visual clues.

**2. Gated Tilting: restrict the candidates before amplifying the visual contrast**

In appendix Equations (15)–(16), the support $S_t$ is the student's top-$K$ at that position, not the teacher's. The teacher scores the same indices in both views. The gate $H_t$ retains candidates whose informative-view probability is at least $\gamma$ times the maximum within that support. Without this check, a token virtually impossible under noise but still implausible under the crop could receive a disproportionate boost. The gate removes these low-baseline candidates from the competition before comparing how much each of the others depends on the image.

Writing the teacher probabilities under the two views as $p_t^+$ and $p_t^-$, the weights inside the gate are:

$$
\tilde q_t(w)\propto p_t^+(w)\left(\frac{p_t^+(w)}{p_t^-(w)}\right)^\lambda,\qquad w\in H_t.
$$

Candidates in $S_t$ outside the gate receive a finite, low floor rather than retaining their untilted weights. The target is renormalized over $S_t$, with no tail probability bucket. Ignoring the floor contribution, appendix Proposition 2 shows that the rate at which expected visual advantage increases with $\lambda$ equals its variance under the gated target. Changing $\lambda$ does not alter the distribution within the gate if the advantages are equal or only one candidate survives. This is a result about the per-position training target, not a guarantee of monotonically increasing accuracy as $\lambda$ grows.

**3. On-Policy Matching: teach a single-view student the preference obtained from two views**

At positions actually visited by the student, the generalized Jensen–Shannon divergence (JSD) aligns student predictions with the gated, tilted target. JSD compares both distributions with their weighted mixture, avoiding direct use of a heavily suppressed target probability in the KL denominator. Appendix Proposition 4 bounds per-position JSD by $\log 2$ and bounds individual student-logit gradient components for a fixed target; it does not give a general bound on the full network gradient norm or guarantee convergence.

The only extra branch is one teacher evaluation of the noise view in the training update phase, outside the student's sampling loop. The two teacher predictions serve only as supervision and are not used to generate the final response. The student therefore does not need to crop the image and compare two sets of scores at inference time; whether it retains the preference must be tested on full images after distillation.

### A Worked Example

Figure 1 illustrates a question about the color of stage-floor lighting: the base model guesses white and the distilled student selects purple. At a shared prefix where the model is about to generate a color, suppose the teacher still favors white in the noise view but gives purple substantially more support only in the crop view. If both candidates pass the gate, tilting moves relative weight toward purple. The student does not see the training crop; it learns to choose a different token at a similar prefix using the full image. Figure 1 does not report the actual token-level probabilities for this illustration.

### Loss & Training

Algorithm 1 samples from the student, constructs a target from the two teacher views, sums JSD over generated positions and updates the student, then brings the teacher toward the student's weights with $\tau=0.05$. The reported setup samples 8 responses per prompt, with $K=100$, $\rho=0.5$, $\lambda=1$, and $\gamma=0.1$, for 1 epoch on Vision-OPD-6K. The supplement also records AdamW with 10 warmup steps and a constant learning rate of $2\times10^{-6}$ afterward, plus GRPO advantage estimation, PPO clipping, and importance-sampling correction between rollout and update. Algorithm 1 primarily describes the distillation branch and does not establish that the experimental training configuration contains no reinforcement learning components.

## Key Experimental Results

### Main Results

Table 1 compares 4B and 9B Qwen3.5 models under a shared protocol: greedy decoding with vLLM, seed 42, at most 32,768 generated tokens, and the same judge model. The selected columns below cover fine-grained perception, holistic understanding, and hallucination. Accuracy is reported in percent, and the average includes all 8 benchmarks in the source table.

| Scale | Method | V* | MMStar | CV-Bench | POPE | 8-benchmark Avg. |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4B | Base | 84.29 | 78.53 | 87.13 | 88.28 | 78.39 |
| 4B | Vision-OPD | 89.53 | 77.93 | 87.00 | 88.93 | 80.44 |
| 4B | VA-OPD | 90.05 | 79.07 | 88.88 | 88.89 | 81.57 |
| 9B | Base | 82.72 | 83.07 | 88.29 | 88.88 | 80.59 |
| 9B | Vision-OPD | 87.43 | 81.93 | 85.51 | 89.82 | 82.52 |
| 9B | VA-OPD | 91.62 | 82.33 | 88.56 | 89.53 | 83.97 |

Relative to Vision-OPD, VA-OPD raises the eight-benchmark mean by 1.13 and 1.45 percentage points at 4B and 9B, respectively. A better average is not a clean sweep: 9B MMStar remains below the base, and ZoomBench remains below Vision-OPD at the same scale (62.84 vs. 64.50). External models in Table 3 follow their original protocols, and the prose calls 91.62 the highest V* score despite listing 92.15 for SenseNova-MARS in the table. The comparison does not support a claim of first place across models on V*.

### Ablation Study

The authors interpret the Table 1 comparison with Vision-OPD as a control with the visual-advantage target disabled. The main text does not isolate disabling the tilt from disabling the gate: with the gate still enabled, Equations (15)–(16) suppress gated-out candidates even at $\lambda=0$, so exact equivalence to an ungated baseline does not follow. The per-position diagnostics below from appendix Table 4 complement the comparison and are not a separate ablation. The authors sample from 200 prompts drawn from the training distribution, yielding 10,714 positions for the base and 8,979 for the step-65 checkpoint.

| Per-position quantity | Base Median | Base 95th Percentile | VA-OPD Median | VA-OPD 95th Percentile |
| --- | ---: | ---: | ---: | ---: |
| Candidates inside gate | 1 | 5 | 1 | 4 |
| Informative-view mass inside gate $P_H$ | 0.982 | 1.000 | 0.997 | 1.000 |
| KL from target to informative view (nats) | 0.041 | 0.829 | 0.009 | 0.798 |
| Equation (22) bound with $P_H$ (nats) | 0.07 | 4.54 | 0.01 | 4.51 |
| Equation (22) bound with $\log K$ (nats) | 4.61 | 9.11 | 4.61 | 8.99 |
| JSD between student and target (nats) | 0.016 | 0.514 | 0.003 | 0.386 |

### Key Findings

- The appendix reports a single gated-in candidate at 57.7% and 67.4% of positions, respectively. This explains why reordering concentrates where candidates actually compete. After matching by informative-view confidence, the target-reshaping KL differs by at most 0.044 nats, so lower overall medians do not establish that the target became more conservative.
- In Figure 3, 9B spatial Relation falls from 96.5 for the base to 82.9 for Vision-OPD, while VA-OPD reaches 95.4. In Table 2, 4B HallusionBench rises from Vision-OPD's 65.93 to 69.51 but remains below the base at 72.66. The degree of recovery depends on the task.
- Appendix Theorem 3 bounds the KL from the target to the restricted informative view, ignoring the gated-out floor contribution. The bound depends on the range of advantages and the mass inside the gate. Rewriting the range bound in terms of the gate threshold and a noise-view probability floor requires each noisy-view probability within the gate to be at least $\delta$. A threshold on the informative view alone does not ensure this.

## Highlights & Insights

- Having the same teacher predict the next token twice at the same prefix prevents shared linguistic preferences from directly becoming the training signal. The target changes with the contrast between candidates, not with how confident the teacher appears in one view.
- Moving visual contrast to post-training preserves the single-view inference interface. In document visual question answering, a related test would use a high-resolution evidence region and an evidence-free view of the same size, then check whether the student reads small text correctly from the full page.

## Limitations & Future Work

- The evidence crops come from existing annotations. The method does not require new labels, but the paper does not verify that the gains are reproducible without crop annotations. The noise view is also only a proxy for the language prior; pure noise, layout-matched occlusion, and matched distractor images could be compared.
- The two scales belong to the same model family, and the paper gives neither variation across training seeds nor measured wall-clock overhead for the extra teacher branch. A shared decoding protocol does not replace repeated training runs. Separate ablations could isolate the gate, tilt strength, and candidate support.
- In the appendix, all four 4B models miss the direction of a car and the orientation of arrows on a low-resolution sign. Reshaping predictions cannot supply details the teacher cannot resolve even in the evidence view. Increasing the effective resolution deserves a separate test on such failures.

## Related Work & Insights

- **vs Vision-OPD**: Both supervise student-sampled prefixes with an EMA teacher that sees evidence crops. Vision-OPD uses the crop-view target directly, whereas VA-OPD reshapes it by contrasting a noise view. This adds a teacher evaluation during training but does not require cropping at inference time.
- **vs Visual Contrastive Decoding**: Both contrast scores with and without the visual evidence and apply a plausibility constraint. Contrastive decoding adjusts scores during generation; VA-OPD uses the contrast to update student weights, with no contrast at inference time.
- **vs GRPO / DAPO**: Standard outcome rewards mark whether a response succeeds, while the new VA-OPD signal compares the visual dependence of candidate tokens at each position. The signals can complement one another; visual advantage here is not a general estimator of return advantage.

## Rating

- Novelty: 4/5. The contribution is turning a visual contrastive decoding operation into an on-policy training target, not inventing a new form of contrast.
- Experimental Thoroughness: 4/5. The paper covers two scales and several benchmark types and provides per-position diagnostics; the gate and tilt still need independent ablations.
- Writing Quality: 3/5. The training–inference distinction is clear, but the support set is specified in the appendix and some claims conflict with the tables.
- Value: 4/5. Mean visual question answering accuracy improves without changing deployment, but gains still depend on the quality of the teacher's evidence.

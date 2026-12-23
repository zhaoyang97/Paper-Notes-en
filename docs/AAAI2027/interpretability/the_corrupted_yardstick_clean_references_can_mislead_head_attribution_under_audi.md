---
title: >-
  [Paper Note] The Corrupted Yardstick: Clean References Can Mislead Head Attribution under Audio-Pipeline Corruption
description: >-
  [AAAI 2027][Audio & Speech][Attention head attribution] A fixed repair operator reveals when text-based head rankings outperform same-path audio references under ordinary audio degradation.
tags:
  - AAAI 2027
  - Audio & Speech
  - Attention head attribution
  - Audio-pipeline degradation
  - Drift subspace
content_hash: 96d2c04d72c578e3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/interpretability/the_corrupted_yardstick_clean_references_can_mislead_head_attribution_under_audi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/interpretability/the_corrupted_yardstick_clean_references_can_mislead_head_attribution_under_audi/) for clean math rendering, diagrams, and cross-venue search.

# The Corrupted Yardstick: Clean References Can Mislead Head Attribution under Audio-Pipeline Corruption

**Conference**: AAAI 2027 (acceptance self-reported by the authors)  
**arXiv**: [2612.07640](https://arxiv.org/abs/2612.07640)  
**Area**: Interpretability  
**Keywords**: attention head attribution, audio-pipeline degradation, text anchor, drift subspace  
**Web**: [https://en.papernotes.org/AAAI2027/interpretability/the_corrupted_yardstick_clean_references_can_mislead_head_attribution_under_audi/](https://en.papernotes.org/AAAI2027/interpretability/the_corrupted_yardstick_clean_references_can_mislead_head_attribution_under_audi/)  

## TL;DR

Using the same attention-head repair for two causal attribution signals, the paper finds that true-class text scores outperform same-path reference similarity on average across 105 audio classification conditions, with differences that depend on the backbone, task, and degradation.

## Background & Motivation

Models such as CLAP match audio embeddings against class text prototypes, so they can perform classification without retraining the encoder for every task. In a frozen deployment, environmental noise changes the recording, and delivery operations such as codecs and bandwidth limits change what actually reaches the model. Intervening on a few attention heads at inference time is possible, but first one must identify which heads harm the task output under the current conditions. A large change in a head's activations need not be harmful; it might preserve useful class evidence.

One apparently convenient test asks whether ablating a head brings a noisy embedding closer to the embedding of the same clip without added noise. But two distinct changes are at work: a reference without added environmental noise has not necessarily bypassed the codec or bandwidth limit. If both clips pass through the degraded pipeline, the reference embedding may preserve the very distortion the repair is meant to remove. A text score instead asks whether the ablation raises support for the true class. The text prototype bypasses the audio pipeline, but changes in its score are informative only to the extent that the model already has some competence on the task.

**Core Idea**: Compare two head rankings under the same downstream repair, then change the reference route separately to distinguish reference distortion from other sources of attribution error.

## Method

### Overall Architecture

The inputs are a frozen audio–text model, class prompts, and calibration audio; the output is a repaired embedding for the model's original readout on a new noisy clip. Calibration proceeds from paired attribution, which decides which heads to repair, to drift fitting, which decides which directions to remove within each head. Inference uses only drift projection: there is no per-head ablation sweep on a new clip, and neither its true label nor a noise-free counterpart is required.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Calibration audio and class prompts"] --> B["Paired Attribution"]
    B -->|Selected heads| C["Drift Fitting"]
    C -->|Fitted subspaces| D["Drift Projection"]
    E["New noisy clip"] --> D
    D --> F["Repaired embedding"]
```

### Key Designs

**1. Paired Attribution: compare two yardsticks on the same ablation**

Both signals use the same per-head intervention: ablate one head's output slice at the frozen audio encoder's attention output projection and compare against an unablated run on the same noisy clip. Text-score attribution averages the before-and-after difference in true-class log-probability for each head. Here $z_{-h}$ and $z$ are the ablated and original noisy embeddings, respectively, $C_c$ is the text prototype of class $c$, $y$ is the true class, and $\tau$ is the temperature:

$$
\Delta_h = \mathbb{E}\big[L(z_{-h},y)-L(z,y)\big],\qquad
L(u,y)=\frac{\cos(u,C_y)}{\tau}-\log\sum_c\exp\!\left(\frac{\cos(u,C_c)}{\tau}\right).
$$

A large positive value means removing that head increases relative support for the true class on average. Some legacy artifacts call the objective a margin, but it subtracts a log-sum-exp over all classes, not the strongest non-target score. Unimodal attribution instead measures how much the same ablation raises cosine similarity to the reference without added noise, then averages over the calibration clips. The reference normally passes through the same input pipeline. These scores describe changes in a readout under a particular intervention, not permanent properties of heads; the same set of interventions can yield two different rankings.

**2. Drift Fitting: separate head selection from estimation of within-head directions**

An attribution ranking identifies which heads warrant intervention, not whether all of their output should be removed. The paper takes the top $K$ heads and estimates each one's activation drift from paired clips without and with added noise, then performs rank-$r=2$ singular value decomposition (SVD) on that drift. This fits an individual low-dimensional drift subspace per head rather than pooling activations across heads to learn shared directions. Calibration uses 250 stratified ESC-50 clips for ranking and 500 clips to fit the subspaces, with 0 dB DEMAND noise and a pipeline condition matching evaluation.

Both rankings use the same fitting procedure and the same $K$: the main comparison does not pair one attribution signal with hard ablation and the other with a softer repair. In the mechanism control, the trusted reference changes the route of the reference used to rank heads; it does not replace the new input with an undegraded version.

**3. Drift Projection: preserve what lies outside the drift subspace of each selected head**

When a new clip is encoded, the fitted drift directions are projected out of the selected heads' outputs; the remaining components and the other heads are left intact. Hard ablation also removes potentially useful directions. For example, on M2D, hard ablation gives a gain of +1.95 percentage points at $K=5$ but −3.80 percentage points at $K=10$. The primary comparison fixes $K=20$, and the method also considers $K$ values of 10, 20, and 40. Model weights stay frozen; fitting is confined to the low-rank calibration subspaces.

The generative speech extension replaces the classification text score with the change in teacher-forced reference transcript log-likelihood when a candidate head is ablated. It scans encoder layers from coarse to fine. This tests transfer of the selection signal, not of an identical repair operator: the main Whisper-family table measures word error rate after ablating 16 selected heads instead of applying the rank-2 projection used in the CLAP grid.

### A Worked Example

In the GLAP µ-law / UrbanSound8K condition, the clip under diagnosis contains added environmental noise, but its counterpart without that noise still passes through µ-law. Ablating a head can raise similarity to that reference without improving the class score. The authors change only the route of the reference used for unimodal attribution so that it bypasses this degradation; correlation with the text-score ranking rises from 0.371 to 0.733. Heads selected with either reference route are evaluated using the same repair procedure. The trusted route improves downstream accuracy by 0.61 percentage points but does not catch up to text-score attribution. The example separates ranking agreement from repair quality: both improve, but they need not improve in proportion.

## Key Experimental Results

### Main Results

The primary grid spans UrbanSound8K, FSD50K, GTZAN, TAU Urban Acoustic Scenes 2020, NSynth, and RAVDESS, with 28,106 distinct clips across the six complete evaluation splits. FSD50K counts whether the top prediction is among the true labels; RAVDESS separates prompt screening from evaluation by actor. GLAP, CLAP-MS, and CLAP-G each have a complete 30-cell grid; MS-CLAP covers only 15 cells over GTZAN, NSynth, and RAVDESS, with no imputation for unevaluated cells. The pipeline conditions are no pipeline degradation, µ-law, low-pass filtering, amplitude clipping, and resampling aliasing. Results are averaged over environmental noise at 0, 6, and 10 dB.

The table gives repaired accuracy with text-score selection minus repaired accuracy with same-path reference selection at $K=20$, in percentage points. The two 95% intervals in Table 1 come from hierarchical bootstraps over conditions and clips, or datasets and clips. Each comparison is paired on the same clips, and the wider interval is used for cross-dataset interpretation.

| Condition (cells) | Text − Unimodal | Cell–clip interval | Dataset–clip interval |
|---|---:|---|---|
| Full grid (105) | +0.38 | [+0.18, +0.60] | [+0.15, +0.62] |
| All GLAP (30) | +0.80 | [+0.34, +1.28] | [+0.07, +1.52] |
| GLAP: µ-law, low-pass, aliasing (18) | +1.05 | [+0.34, +1.75] | [+0.06, +2.07] |
| GLAP: same three plus clipping (24) | +0.83 | [+0.25, +1.40] | [−0.02, +1.67] |
| CLAP-MS (30) | +0.04 | [−0.30, +0.43] | [−0.31, +0.53] |
| CLAP-G (30) | +0.30 | [−0.02, +0.66] | [+0.06, +0.54] |
| MS-CLAP (15) | +0.36 | [−0.01, +0.77] | [−0.03, +0.78] |

At fixed $K=20$, the average paired accuracy difference across 105 conditions is +0.38 percentage points, with the wider 95% interval [+0.15, +0.62]. The advantage is uneven: including clipping for GLAP gives a wider interval that crosses zero, and CLAP-G's narrower dataset interval alone does not settle the comparison. At the cell level, 43 favor text and 17 favor the unimodal signal with intervals excluding zero; 45 intervals include zero. There is no cell-level multiple-comparison correction, so the paper emphasizes pooled results.

### Ablation Study

Figure 4 changes the source of the reference for unimodal attribution and reports the paired repair accuracy with the trusted route minus that with the degraded route. The three comparisons match clips, labels, baseline predictions, signal-to-noise ratios, random seeds, and protocol. This is a mechanism control, not a component-removal ablation of the repair pipeline.

| GLAP condition | Trusted − degraded reference (percentage points) | 95% interval | Note |
|---|---:|---|---|
| µ-law / UrbanSound8K | +0.61 | [+0.27, +0.95] | Improves repair without closing the gap to text-score selection |
| Aliasing / UrbanSound8K | −1.69 | [−2.25, −1.14] | Switching references makes repair worse |
| µ-law / FSD50K | +0.18 | [−0.07, +0.42] | Improvement is inconclusive |

A label-access control in the same GLAP µ-law / UrbanSound8K condition substitutes the model's noisy-clip prediction as a pseudo-label. Text-score selection improves on the unrepaired baseline by +3.23 percentage points with a 95% interval of [+2.82, +3.62]; the true-label version gains +3.56, and unimodal selection gains +1.02 with an interval of [+0.75, +1.27]. This rules out access to true labels as the sole explanation for the advantage in this cell, but does not show that text anchors always win.

### Key Findings

- GLAP has no clear text advantage on near-chance tasks. On RAVDESS, for example, baseline accuracy is about 1.4 times chance and the paired difference is a nonsignificant −0.50 percentage points. NSynth retains a +0.41 percentage-point advantage at 2.1 times chance, suggesting a descriptive gradient rather than a deployable threshold.
- In Figure 5, the Spearman correlation between observational proxy scores and the causal text ranking does not exceed 0.24. Across noise types on HTSAT / UrbanSound8K, the mean off-diagonal Jaccard overlap for the top 40 heads is only 0.17, and matched versus mismatched calibration yields average repair gains of +3.40 versus +1.21 percentage points.
- On LibriSpeech, paired word error rate differences for text-minus-unimodal selection are −4.6 and −9.6 percentage points for Voxtral and Qwen2-Audio respectively (lower is better). The Conformer-based Granite reverses the order at +1.85, with a 95% interval of [+0.29, +3.71]. For CLIP, text-score-selected repair gives positive gains in 11 of 12 vision conditions, which supports the direction of the result but does not constitute 11 significant wins over unimodal selection.

## Highlights & Insights

- The paper does not substitute “which repair procedure scores better” for “which signal selects better heads.” Holding the intervention operator fixed makes the ranking the explicit difference between the two arms.
- The reference-route intervention supplies one positive example and two boundary cases. A different reference can improve ranking and accuracy, but even in the positive case the reference route does not account for the entire gap.
- “No added noise” describes one axis, not the quality of the whole encoding chain. When a diagnostic depends on several input branches, recording the processing on each branch is more informative than documenting only the test clip.

## Limitations & Future Work

- Cross-dataset pooling has only six top-level clusters. A plain t-interval across the six per-task GLAP degradation effects is [−0.4, +2.5]. The results do not guarantee generalization to a population of unseen audio tasks.
- Except for actor-disjoint RAVDESS, class prompts were not selected on separate development splits. TAU scene labels overlap with the environments in DEMAND, so added noise may supply class cues; individual TAU results can also change with $K$.
- Bypassing the audio pipeline with a text anchor does not replace validation on the target architecture and task. A preregistered test on held-out tasks and backbones could check whether baseline competence predicts attribution benefits and separate encoder damage from other bottlenecks.
- This note covers the arXiv v2 main text only. The local cache does not include the referenced supplement, so its detailed comparisons, intervals, and pilots were not verified.

## Related Work & Insights

- **vs TextSpan / AAT**: TextSpan uses text to explain visual representations carried by CLIP heads, while AAT searches head sets with a contrastive score. This paper compares the reliability of two attribution scores derived from the same head-wise intervention under input-pipeline degradation.
- **vs MAGS**: MAGS uses error AUROC as an indicator of whether head activations distinguish errors. The comparison here separates finding activations associated with errors from finding heads whose ablation restores class evidence.
- **vs CLAP readout adaptation**: Readout methods adjust class scores, whereas this work uses the downstream readout to assess repairs inside the encoder. A comparison that changes the repair operator cannot be treated as a pure attribution comparison.

## Rating

- Novelty: 4/5. Treating the reference route as a testable variable is more informative than proposing another selection score alone.
- Experimental Thoroughness: 4/5. Complete evaluation splits and a reversal case are valuable, but architectural transfer and mechanism replication remain limited.
- Writing Quality: 4/5. The paper distinguishes the attribution objective, the repair operator, and the scope of the evidence.
- Value: 4/5. It provides concrete validation principles for diagnosing frozen models under common audio degradation.

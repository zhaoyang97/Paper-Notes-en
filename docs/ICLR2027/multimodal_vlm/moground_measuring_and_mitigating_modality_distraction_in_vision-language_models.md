---
title: >-
  [Paper Note] MoGround: Measuring and Mitigating Modality Distraction in Vision-Language Models
description: >-
  [ICLR 2027][Multimodal VLM][Modality Distraction] Introduces MoGround, a multi-domain dataset verified for single-modality answerability, showing distraction scales inversely with grounding strength (r=-0.90) and cutting distraction by 29%-51% via a weight-space robustness vector at 0.1pp capability cost.
tags:
  - ICLR 2027
  - Multimodal VLM
  - Modality Distraction
  - Modality Grounding
  - Robustness Vector
date: 2026-12-19
content_hash: 635ec99175efe52d
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/multimodal_vlm/moground_measuring_and_mitigating_modality_distraction_in_vision-language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/multimodal_vlm/moground_measuring_and_mitigating_modality_distraction_in_vision-language_models/) for clean math rendering, diagrams, and cross-venue search.

# MoGround: Measuring and Mitigating Modality Distraction in Vision-Language Models

**Conference**: ICLR 2027  
**arXiv**: [2609.33431](https://arxiv.org/abs/2609.33431)  
**OpenReview**: [https://openreview.net/forum?id=aTR4IGyJOr](https://openreview.net/forum?id=aTR4IGyJOr)  
**Code**: [https://github.com/LuckerZOfficiaL/Modality-Distraction](https://github.com/LuckerZOfficiaL/Modality-Distraction)  
**Area**: Multimodal VLM  
**Keywords**: modality distraction, modality grounding, vision-language models, weight-space robustness vector, multimodal benchmark  
**Web**: [https://en.papernotes.org/ICLR2027/multimodal_vlm/moground_measuring_and_mitigating_modality_distraction_in_vision-language_models/](https://en.papernotes.org/ICLR2027/multimodal_vlm/moground_measuring_and_mitigating_modality_distraction_in_vision-language_models/)  

## TL;DR
This paper introduces MoGround, a multi-domain vision-language dataset in which every question is verified to be answerable from exactly one modality, showing across seven open-source VLMs that distraction scales inversely with grounding strength ($r=-0.90$) and mitigating vision-side distraction by 29%–51% via a task-arithmetic weight-space robustness vector at an average cost of only 0.1 percentage points in general multimodal accuracy.

## Background & Motivation
Vision-language models (VLMs) are widely observed to over-rely on language priors, answering from text even when visual evidence carries substantial information. This paper defines a strict reliability failure called **modality distraction**: a model answers a question correctly when given only one modality, yet flips to a wrong answer once answer-irrelevant content from the other modality is added. Prior literature is divided on the direction of this failure. One line of work (e.g., Deng et al., 2025; Liu et al., 2026) portrays distraction as asymmetric, with irrelevant text degrading visual answering while irrelevant images barely affect textual answering; another line (e.g., Cai et al., 2025) treats it as bidirectional.

This disagreement persists because existing vision-language probes focus heavily on natural photographs and rarely verify per-item single-modality answerability. Without confirming that the answer lives in exactly one modality, evaluations conflate "the model ignored the image" with "the image never carried the answer," and blur pure distraction under irrelevant context with modality preference under explicit cross-modal conflict. Moreover, comparing overall V+T accuracy against unimodal accuracy mixes items broken by irrelevant context with items coincidentally fixed by it, obscuring the underlying mechanism and preventing targeted mitigation.

To close this gap, the authors enforce per-item single-modality answerability from data construction onward, combining dual-oracle three-condition filtering with human audits to build MoGround, measuring distraction strictly as a conditional flip rate on unimodally solved items, and leveraging the dataset's verified modality labels to train a scalable weight-space robustness vector. **Core idea: isolate modality distraction through a per-item single-modality verification pipeline, uncover that distraction is governed inversely by a model's own grounding strength and erupts abruptly in mid-to-late layers, and suppress it at zero inference overhead via a LoRA weight-space robustness vector trained with adversarial captions and KL anchoring.**

## Method

### Overall Architecture
MoGround forms a three-stage closed loop spanning verified dataset construction, mechanistic distraction diagnosis, and weight-space mitigation. First, starting from four visually distinct image-caption domains—natural photos (DCI), statistical charts (VisText), fine-art paintings (SemArt), and medical radiology (ROCO)—a two-stage generate-and-verify pipeline builds the core pool MoGround-Base (3,418 items), complemented by a hand-authored hard subset MoGround-Human (125 items) and a bidirectional non-saturated pool MoGround-Retrieved (4,757 items) drawn from A-OKVQA and RACE-High with CC3M distractors. Second, every backbone is evaluated under image-only ($V$), text-only ($T$), and image+text ($VT$) conditions, computing conditional flip rates strictly on items solved from the grounded modality alone, followed by grounding-strength regression, answer-margin analysis, and logit-lens layer tracing. Third, a fixed LoRA adapter is fine-tuned on the MoGround-Base training split over the language model's attention projections and merged into the base weights as a scalar-weighted robustness vector $\Delta$, enabling deployment with zero extra inference cost.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["4 Visual Domains + VQA / Reading Benchmarks<br/>DCI / VisText / SemArt / ROCO / A-OKVQA / RACE-High"] --> B["Single-Modality Verification Pipeline<br/>3-Condition Filter + Cross-Oracle & Human Audit + Retrieved Pool"]
    B --> C["Conditional Flip-Rate & Grounding-Strength Diagnosis<br/>Measure V/T-Distr & Asymmetry on Unimodally Solved Items"]
    C --> D["Answer-Margin & Mid-to-Late Layer Tracing<br/>Pre-Caption Margin Prediction + Logit-Lens Commit Depth"]
    B -->|MoGround-Base Train Split| E["Weight-Space Robustness Vector Mitigation<br/>Adversarial Captions + 2x Text Loss & KL Anchor + w-Scaled Merge"]
    E --> F["Merged VLM<br/>Zero Extra Inference Overhead"]
```

### Key Designs

**1. Single-Modality Verification Pipeline: Guaranteeing every answer lives in exactly one modality**

Existing modality-bias benchmarks either assume visual indispensability without testing it or append unverified distractors that may leak or contradict the answer. MoGround-Base resolves this through a two-stage generate-then-verify pipeline. An oracle LLM (Claude Sonnet 4.6 for DCI and VisText; Gemini 3 Flash for SemArt and ROCO) first generates four-option multiple-choice questions from real image-caption pairs, injecting the answer into the caption for text-grounded items and keeping it exclusively visible in the image for vision-grounded items. In the verification stage, the oracle answers each candidate under $V$, $T$, and $VT$ conditions, keeping only items matching an exact single-modality signature: vision-grounded items must be answered correctly under $VT$ and $V$ while failing under $T$, and text-grounded items symmetrically. This behavioral gate rejects 74.5% of generated candidates (from 46.9% on ROCO to 85.9% on VisText). To verify that the guarantee is not an artifact of one oracle, the authors cross-check 240 items with the non-generating oracle (94% agreement) and conduct two independent human audits on 250 items (single-modality guarantee holds for 97.6% and 96.8%, with at most 1.6% cross-modal leakage).

Because MoGround-Base's text-grounded items sit near ceiling across all evaluated models (99%–100% T-only accuracy), two harder pools complete the benchmark. MoGround-Human provides 125 items whose captions are hand-written by a human annotator to mention distractor-option terms without ever revealing the answer. MoGround-Retrieved pairs native vision questions from A-OKVQA and exam-grade reading comprehension passages from RACE-High with topically similar distractors retrieved from CC3M via `all-mpnet-base-v2`, then runs two independent Claude Sonnet 4.6 irrelevance audits to drop 9.6% leaking or contradicting items, yielding 4,757 clean items (human audit on 200 kept items finds only a single genuine leak). Together, the three pools cover visual diversity, tempting human distractors, and balanced bidirectional difficulty.

**2. Conditional Flip-Rate & Grounding-Strength Diagnosis: Isolating distraction and unifying its direction**

Irrelevant context simultaneously breaks items a model gets right unimodally and occasionally fixes items it gets wrong, so raw $VT$ minus $V$ accuracy obscures true distraction. The authors therefore define vision distraction (V-Distr) as the conditional fraction of a model's $V$-only-correct vision items that flip to a wrong option when the irrelevant caption is added, and text distraction (T-Distr) symmetrically. Because conditioning is model-relative, distraction always measures a capability the model demonstrably possesses and loses. Defining a model's unimodal accuracy in a modality as its **grounding strength**, distraction asymmetry as V-Distr minus T-Distr, and grounding gap as T-only minus V-only accuracy reveals a single empirical law across all 70 backbone × domain × modality configurations:

$$\text{distraction} \approx a - b \cdot \text{grounding}, \quad a \approx 27,\; b \approx 0.26$$

Fitted once by least squares across all seven backbones, this shared line achieves Pearson $r=-0.90$ overall ($r=-0.82$ within vision configurations alone) and predicts held-out backbones within 1.60 percentage points on average, outperforming parameter scale ($r=+0.085$) and distractor-modality strength ($r=-0.220$). On MoGround-Retrieved, grounding gap correlates with distraction asymmetry at $r=+0.86$: Qwen2.5-VL-3B/7B show text-over-vision distraction because their vision side is slightly weaker, whereas four other backbones show the exact opposite because their text grounding is weaker. Downscaling image resolution inside each fixed backbone reproduces the same slope across 84 configurations ($r=-0.91$), ruling out cross-model architectural confounds.

**3. Answer-Margin & Mid-to-Late Layer Tracing: Pinpointing when and why distraction strikes**

To uncover why weaker grounding causes flips and whether inference-time activation steering can repair them, the authors examine pre-caption confidence and layer-wise dynamics. Computing the **answer margin**—the logit gap between the correct option and the highest wrong option in the image-only forward pass—predicts which items will flip once the caption is attached at AUROC 0.87 on MoGround-Base and 0.92 on MoGround-Retrieved, before the model ever sees the caption. Distraction thus exploits narrow decision margins already present in the unimodal representation.

Applying a logit lens to per-layer residuals shows that option probabilities hover near the 1/4 chance line until a mid-to-late **commit layer** (45%–89% depth, with stronger-grounded models committing later at $r=+0.88$), where robust items abruptly lock onto the correct option while distracted items abruptly commit to the caption-induced wrong option. Crucially, when the authors train Top-$K$ sparse autoencoders (SAEs) on Qwen2.5-VL-3B and LLaVA-NeXT-8B and test SAE feature ablation, rank-1 probe direction removal, and probe-gated patching, neither sparse features nor dense linear directions outperform random controls. Only substituting an item's own clean image-only residual $h_V$ under an oracle gate recovers 75%–100% of flips—while ungated patching collapses text accuracy by 27–70 percentage points. This negative result demonstrates that distraction lacks a shared steerable activation direction and motivates a weight-space intervention.

**4. Weight-Space Robustness Vector Mitigation: Adversarial captions, KL anchoring, and task-arithmetic scaling**

Because MoGround-Base provides verified single-modality labels, it directly enables a lightweight weight-space remedy. On the 2,050-item MoGround-Base training split, the authors fine-tune a shared-configuration LoRA adapter (rank 16, $\alpha=32$) solely on the language model's attention projections ($q/k/v/o$, keeping the vision tower frozen) with an asymmetric objective. Vision-grounded items are paired half the time with their true irrelevant caption and half the time with an **adversarial caption** written by Gemini 3 Flash with the image in context—matching the scene, style, and length while altering only the queried detail to point toward the most confusable wrong option (covering 89.3% of vision training items). Text-grounded items always retain both image and caption, receive double cross-entropy weight to offset smaller count, and are anchored to the frozen base model's answer-token distribution via a KL term (weight 2.0) to preserve reading comprehension.

Multiplying the learned LoRA factors produces a single weight update—the **robustness vector** $\Delta$—merged into base weights via task arithmetic as $W' = W_0 + w\Delta$. Sweeping $w \in \{0, 0.25, 0.5, 0.75, 1, 1.5\}$ on the selection split shows distraction bottoming out around $w \in [0.5, 0.75]$ before regrowing while general capability degrades monotonically past the minimum (down to -10.3pp in the worst model at $w=1.5$). Selecting $w=0.5$ once across all backbones yields a merged model that is byte-identical in inference architecture to the base VLM, requiring no gate, no second forward pass, and no extra tokens.

### Loss & Training
All seven backbones share identical training hyper-parameters without per-model tuning: LoRA ($r=16$, $\alpha=32$) on language-model $q/k/v/o$ projections, trained for 2 epochs on the 2,050-item MoGround-Base train split with learning rate $10^{-4}$, batch size 1, gradient accumulation 8, and cross-entropy computed solely on the answer token. Vision items alternate 50/50 between true and adversarial captions (never dropping captions); text items keep both inputs with 2× cross-entropy weight plus a 2.0-weighted KL anchor to the frozen base model. Four random seeds are trained per backbone (varying adversarial sampling and example order). Hyper-parameter selection ($w=0.5$) uses only the selection pool (MoGround-Base val, first half of MoGround-Retrieved, and questions 1–400 of MMStar, MMBench, ScienceQA, and SEED-Bench), while all reported numbers come from a single evaluation on the held-out reporting pool (MoGround-Base test, all 125 MoGround-Human items, second half of MoGround-Retrieved, and questions 401–800 of the four capability benchmarks).

## Key Experimental Results

### Main Results
Comparison of the robustness vector ($w=0.5$, 4-seed average) against prompting, zero-shot CoT, and M3ID contrastive decoding averaged across all seven open-source VLMs (Table 4 in the paper):

| Method | MoGround-Base Test V-Distr (Rel.) | MoGround-Human V-Distr (Rel.) | MoGround-Retrieved V-Distr (Rel.) | Capability $\Delta$ (pp) |
|--------|-----------------------------------|-------------------------------|-----------------------------------|--------------------------|
| Baseline (No Intervention) | 0.076 (—) | 0.274 (—) | 0.026 (—) | — |
| Prompt Instruction | 0.083 (+10%) | 0.299 (+4%) | 0.029 (-1%) | +0.3 |
| Zero-Shot Chain-of-Thought | 0.120 (+57%) | 0.318 (+20%) | 0.047 (+158%) | -1.5 |
| M3ID Contrastive Decoding | 0.053 (-27%) | 0.229 (-19%) | 0.026 (+1%) | +0.3 |
| **Robustness Vector ($w=0.5$)** | **0.037 (-51%)** | **0.136 (-47%)** | **0.019 (-29%)** | **-0.1** |

Per-backbone breakdown of the robustness vector at $w=0.5$, showing distraction reduction on every backbone and every reporting pool (Table 3 in the paper):

| Backbone | Base Test Base / Red. | Human Base / Red. | Retrieved Base / Red. | Capability Base / $\Delta$ (pp) |
|----------|-----------------------|-------------------|-----------------------|---------------------------------|
| Qwen2.5-VL-7B | 5.7% / -65% | 11.3% / -4% | 2.6% / -16% | 78% / +0.2 |
| InternVL3-8B | 2.2% / -33% | 11.3% / -47% | 1.6% / -38% | 83% / -0.5 |
| Qwen2.5-VL-3B | 5.6% / -53% | 29.6% / -58% | 2.8% / -20% | 72% / -0.2 |
| LLaVA-OV-7B | 7.3% / -73% | 13.3% / -67% | 0.4% / -25% | 81% / +0.2 |
| LLaVA-NeXT-8B | 11.5% / -47% | 40.5% / -47% | 2.4% / -39% | 70% / -0.5 |
| Qwen2-VL-2B | 8.2% / -49% | 30.4% / -56% | 2.8% / -31% | 71% / -1.2 |
| LLaVA-1.5-7B | 12.6% / -38% | 55.6% / -52% | 6.0% / -30% | 59% / +0.9 |
| **Average** | **7.6% / -51%** | **27.4% / -47%** | **2.6% / -29%** | **73% / -0.1** |

### Ablation Study
Component ablation of the robustness vector and controlled same-data comparison against the objective of Cai et al. (2025) on Qwen2.5-VL-3B and LLaVA-NeXT-8B (Tables 20 and 21):

| Backbone & Config | Base Test V-Distr $\Delta$ | Human V-Distr $\Delta$ | Retrieved V-Distr $\Delta$ | Capability $\Delta$ (pp) | Note |
|-------------------|----------------------------|------------------------|----------------------------|--------------------------|------|
| Qwen2.5-VL-3B: Full Robustness Vector | **-53%** | **-58%** | -20% | -0.2 | full recipe (4 seeds); Retrieved overall acc. +0.1pp |
| Qwen2.5-VL-3B: Plain LoRA SFT | -32% | -35% | -15% | +0.1 | true captions + CE only; T-Distr rises +1.3pp |
| Qwen2.5-VL-3B: w/o Adversarial Captions | -39% | -33% | -10% | -0.8 | keeps KL anchor, drops adversarial captions; weaker on all pools |
| Qwen2.5-VL-3B: Cai et al. (2025) Objective | -50% | -36% | **-21%** | +0.0 | same data & LoRA; weaker on Human, Retrieved overall acc. -1.2pp |
| LLaVA-NeXT-8B: Full Robustness Vector | **-47%** | **-47%** | **-39%** | -0.5 | full recipe; best across all three pools |
| LLaVA-NeXT-8B: Plain LoRA SFT | -39% | -41% | -32% | 0.0 | captures 60%–87% of full gain but trails on every pool |
| LLaVA-NeXT-8B: w/o Adversarial Captions | -27% | -19% | -13% | +0.8 | removing adversarial captions cuts Human & Retrieved gains by >50% |

### Key Findings
- **Non-natural visual domains are much more vulnerable, and distraction is semantic rather than length-driven**: On MoGround-Base, statistical charts and radiology average 11.3% and 10.5% vision distraction versus 6.8% on natural photos (with a non-natural-to-natural ratio of 1.55×–2.58× on five of seven models). Replacing the true caption with length-matched mismatched captions, word-shuffled captions, or neutral filler strictly lowers flip rates on all seven models (mean dropping from 7.8% to 5.8%, 5.6%, and 3.6%), proving that fluent, scene-relevant text is the strongest distractor.
- **Prompting and CoT backfire, and scaling alone does not cure distraction**: Explicit instructions to trust the image raise Base Test distraction by +10%, while zero-shot CoT worsens all three pools (+57%, +20%, +158%) and costs -1.5pp in capability (e.g., LLaVA-OneVision jumps from 5 to 37 distraction events on Retrieved). Extending to InternVL3-14B, Qwen3-VL-32B, and Gemma-4-E4B confirms that doubling size within a family does not automatically reduce distraction, yet the robustness vector consistently reduces distraction on all three pools within 0.4pp capability change; frontier models Gemini 3.5 Flash and Claude Sonnet 5 still exhibit 9.1% and 11.7% vision distraction on MoGround-Human.
- **Gains transfer to free-form generation and cue-filtered training sets**: Removing answer options and evaluating free-form generation still yields vision distraction reductions across all seven backbones (-39% on Base Test, -24% on Human, -11% on Retrieved). Furthermore, filtering out items with surface word cues (reducing a retrained modality classifier to chance AUROC 0.46–0.50) and training the vector solely on the remaining items still cuts distraction by 47%–57%, confirming the vector learns genuine cross-modal robustness rather than dataset artifacts.

## Highlights & Insights
- **Separating pure distraction from bias and conflict via per-item verification**: By enforcing three-condition ($V$, $T$, $VT$) single-modality signatures and measuring conditional flip rates strictly on unimodally solved items, MoGround turns modality distraction into a clean, comparable metric free from cross-modal leakage and broken-vs-fixed cancellation.
- **Resolving a standing debate with one linear law**: Showing that distraction asymmetry follows a model's grounding gap ($r=+0.86$) and obeys a single inverse grounding-strength law ($r=-0.90$ across models, $r=-0.91$ under within-model resolution sweeps) overturns the assumption of universal text dominance and reframes mitigation around strengthening weak-modality confidence.
- **Falsifying simple activation steering before proposing a zero-overhead weight-space fix**: Rather than stopping at an inference-time heuristic, the authors use SAE ablations, linear probes, and $h_V$ patching to prove distraction has no shared steerable activation direction, motivating a task-arithmetic LoRA robustness vector that merges offline with zero latency overhead and transfers cleanly to multimodal RAG or noisy-context filtering.

## Limitations & Future Work
- **Centered on multiple-choice and single-modality items**: Although the robustness vector transfers to free-form generation, the grounding-strength law, answer-margin analysis, and commit-layer findings are measured in four-option forced choice, and every MoGround item is answerable from one modality alone—leaving complementary two-modality reasoning, retrieval pipelines, and agentic workflows untested.
- **Modest baseline flip rates and a slight vision-vs-text trade-off**: Because natural single-modality distraction is modest on MoGround-Retrieved (2%–3%), conditional reductions translate to a small +0.6pp end-to-end accuracy gain there (compared to +4.4pp on Base Test and +4.7pp on Human). Moreover, every intervention that lowers vision distraction slightly increases text distraction (e.g., +2.4pp T-Distr on LLaVA-NeXT-8B), pointing to bidirectional robustness without trade-offs as an open problem.
- **Oracle version drift and small human subset**: MoGround-Base generation relies on proprietary oracle versions (Claude Sonnet 4.6 and Gemini 3 Flash) that may change over time, making exact pipeline regeneration difficult despite frozen dataset release, while MoGround-Human contains only 125 items with wider confidence intervals. Future work can expand human-authored distractors and extend single-modality verification to audio-visual omni-modal models.

## Related Work & Insights
- **vs Cai et al. (2025) (Modality Interference)**: Cai et al. inject unrelated or misleading inputs on task-level benchmarks without per-item single-modality verification and fine-tune full weights with embedding-space adversarial perturbations and consistency loss; on identical MoGround data, their objective trails the robustness vector on MoGround-Human (-36% vs -58%) and drops Retrieved overall accuracy by -1.2pp (vs +0.1pp).
- **vs IR-VQA (Yang et al., 2026)**: IR-VQA adds plausible irrelevant context in both modalities and uses a router to gate context trust, but lacks per-item grounding verification; this paper's probe-gated patching experiments show learned routers repair very little without oracle labels (only -2% to -22%), whereas offline weight merging avoids brittle online routing.
- **vs M3ID Contrastive Decoding (Favero et al., 2024)**: M3ID is the strongest training-free baseline, contrasting image+text logits against text-only logits, yet it achieves roughly half the robustness vector's gains on Base Test (-27% vs -51%) and Human (-19% vs -47%), fails on Retrieved (+1%), and doubles inference forward passes.
- **vs Zhang et al. (2026) / He et al. (2026) (Activation Preference Steering)**: Prior work steers global modality preference under image-text conflict via a single activation direction; this paper establishes the complementary negative result for irrelevant-context distraction—no shared sparse or dense activation direction fixes per-item flips.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces per-item single-modality verification to isolate modality distraction, refutes universal text-over-vision dominance with a unified grounding-strength law, and delivers a zero-overhead weight-space robustness vector.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 4 visual domains, 3 pools, 7+3 open-source VLMs, and 2 frontier models, backed by dual human audits, resolution sweeps, logit-lens tracing, SAE ablations, and controlled baseline comparisons.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, coherent empirical progression, and candid discussion of word cues, negative steering results, and scope boundaries.
- Value: ⭐⭐⭐⭐⭐ Establishes a rigorous benchmark and verification protocol for multimodal reliability alongside a practical, deployable mitigation recipe.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] DeepAlign: Mitigating Modality Conflict through Modality-Specific Alignment](../../CVPR2026/multimodal_vlm/deepalign_mitigating_modality_conflict_through_modality-specific_alignment.md)
- [\[NeurIPS 2026\] Diagnosing and Mitigating Modality Interference in Multimodal Large Language Models](../../NeurIPS2026/multimodal_vlm/diagnosing_and_mitigating_modality_interference_in_multimodal_large_language_mod.md)
- [\[ICLR 2027\] RISE: Reliable Improvement in Self-Evolving Vision-Language Models](rise_reliable_improvement_in_self-evolving_vision-language_models.md)
- [\[ICLR 2027\] SIMIT: Self-Improving Vision-Language Models via Imagination at Test-Time](simit_self-improving_vision-language_models_via_imagination_at_test-time.md)
- [\[NeurIPS 2025\] SD-VLM: Spatial Measuring and Understanding with Depth-Encoded Vision-Language Models](../../NeurIPS2025/multimodal_vlm/sd-vlm_spatial_measuring_and_understanding_with_depth-encoded_vision-language_mo.md)

</div>

<!-- RELATED:END -->

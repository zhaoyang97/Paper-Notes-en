---
title: >-
  [Paper Note] Suppressing the Shortcut Hidden Behind the Gains of VideoLLM Fine-Tuning
description: >-
  [ICLR 2027][Video Understanding][VideoLLM Fine-Tuning] VETO projects LoRA updates onto the orthogonal complement of a calibrated text-only activation subspace, suppressing textual shortcuts during VideoLLM SFT at 1.06x cost while outperforming SFT across six shifted benchmarks.
tags:
  - ICLR 2027
  - Video Understanding
  - VideoLLM
  - Shortcut Learning
  - Orthogonal Projection
  - LoRA
date: 2026-12-19
content_hash: d380a9eafde7be82
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_understanding/suppressing_the_shortcut_hidden_behind_the_gains_of_videollm_fine-tuning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_understanding/suppressing_the_shortcut_hidden_behind_the_gains_of_videollm_fine-tuning/) for clean math rendering, diagrams, and cross-venue search.

# Suppressing the Shortcut Hidden Behind the Gains of VideoLLM Fine-Tuning

**Conference**: ICLR 2027  
**arXiv**: [2611.25776](https://arxiv.org/abs/2611.25776)  
**Code**: [https://github.com/Youngwoo-git/VETO](https://github.com/Youngwoo-git/VETO)  
**Area**: Video Understanding  
**Keywords**: VideoLLM fine-tuning, shortcut suppression, orthogonal projection, LoRA, out-of-distribution generalization  
**Web**: [https://en.papernotes.org/ICLR2027/video_understanding/suppressing_the_shortcut_hidden_behind_the_gains_of_videollm_fine-tuning/](https://en.papernotes.org/ICLR2027/video_understanding/suppressing_the_shortcut_hidden_behind_the_gains_of_videollm_fine-tuning/)  

## TL;DR
To stop Video Large Language Models (VideoLLMs) from silently acquiring video-bypassing textual shortcuts during supervised fine-tuning (SFT), this paper introduces VETO, which calibrates the base model's text-only activation subspace and projects every LoRA update onto its orthogonal complement, suppressing shortcuts at 1.06x SFT cost while matching in-distribution accuracy and beating SFT on all six unseen shifted benchmarks.

## Background & Motivation
Supervised fine-tuning (SFT) remains the primary stage for adapting pretrained VideoLLMs to downstream video question answering (QA) and grounding their reasoning in temporal visual semantics—even reinforcement learning (RL) pipelines still build on top of SFT. Yet video QA datasets harbor subtle textual regularities that SFT eagerly exploits. Constructing 16 hard-negative action families from Something-Something v2 (SSv2) and applying strict blind filtering (discarding every item the base model answers correctly across three shuffled text-only trials, pushing base text-only accuracy down to 19.3%, below the 25.7% uniform chance), the authors show that standard LoRA SFT still drives text-only accuracy up to 49.8% (+30.5 points). Worse, this shortcut emerges from the very first epoch, appears with as few as 1k training items, and recurs across all seven tested VideoLLMs spanning five language model families from 3B to 32B parameters.

The danger of this shortcut is that in-distribution accuracy hides it. On SSv2, full-input accuracy climbs from 49.1% to 89.6%, making the shortcut look like a harmless companion to visual reading. Under distribution shift on Perception Test, however, the same SFT model yields zero full-input gain over the base model (61.1% vs. 61.1%) while its text-only accuracy still jumps by 17.0 points—evidence that the learned textual shortcut actively displaces visual evidence once question and option styles change. Existing remedies miss the root cause: data filtering requires defining the shortcut regularity in advance, which is intractable for residual option-wording cues; loss-level penalties (such as LMH and mDPO) and decoding-time adjustments (such as VCD) constrain outputs rather than weight updates, typically trading away accuracy or multiplying training cost.

Because pre-training filtering fails to stop the shortcut and post-hoc correction comes too late, intervention must act directly on the parameter updates where the shortcut is written. Regardless of what surface textual pattern SFT latches onto, any text-only inference pathway must traverse the activation subspace occupied by text-only inputs in the base model. **Core idea: calibrate the leading subspace of text-only activations at every adapted linear module of the base model once, then project the LoRA weight update onto its orthogonal complement at every optimizer step—preserving the base model's existing language prior while preventing SFT from writing new text-only pathways.**

## Method

### Overall Architecture
Video-Evidence Training via Orthogonal projection (VETO) separates shortcut suppression into a one-off pre-training calibration phase and a lightweight per-step projection during standard LoRA fine-tuning, leaving the dataset, loss function, and optimizer schedule unchanged. Calibration runs once per VideoLLM backbone on unlabeled text-only prompts to extract the dominant directions of text-only activations at each layer; during fine-tuning, each LoRA down-projection matrix is projected onto the orthogonal complement of that subspace after every optimizer step, blocking shortcut updates while leaving video-driven directions open for adaptation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Unlabeled Calibration Set<br/>(400 text-only prompts)"] --> B["Text-Only Subspace Calibration<br/>Collect activations & extract top eigenvectors"]
    B --> C["Build Per-Layer Orthogonal Projector P"]
    D["Full-Input Video QA Training Data"] --> E["Standard LoRA Gradient Step"]
    C --> F["Per-Step LoRA Orthogonal Projection<br/>Right-multiply A by P after each step"]
    E --> F
    F --> G["Video-Grounded Fine-Tuned VideoLLM"]
```

### Key Designs

**1. Text-Only Subspace Calibration: locating shortcut directions without defining them**

Instead of enumerating dataset-specific linguistic biases, VETO geometrically identifies where the base model processes text alone. A small unlabeled calibration set of 400 items is drawn by stratified sampling across action families and held out from training. Feeding each item into the frozen base model without video, VETO collects the input activations $H_{\text{text}}^{l} \in \mathbb{R}^{d_{\text{in}} \times n_{\text{text}}}$ across all text token positions for every adapted decoder linear module (`q`, `k`, `v`, `o`, `gate`, `up`; `down` is left untouched) and computes the uncentered second-moment matrix:

$$C^{l} = \frac{1}{n_{\text{text}}} H_{\text{text}}^{l} (H_{\text{text}}^{l})^{\top}$$

Leaving $C^{l}$ uncentered is deliberate: the mean direction of text-only activations is occupied by text just like any principal variance direction and must stay inside the suppressed subspace. Eigendecomposing $C^{l}$ in descending order, VETO retains the smallest rank $r^{l}$ whose leading eigenvalues capture at least a fraction $\rho$ of the trace ($\rho = 0.95$ by default), forming an orthonormal basis $U_{1}^{l} \in \mathbb{R}^{d_{\text{in}} \times r^{l}}$. Empirically, this subspace is a stable property of the backbone rather than the specific calibration items: on Qwen2.5-VL-7B ($d_{\text{in}} = 3{,}584$), an average rank of $\bar{r} = 250$ (just 7.0% of input dimensions) covers 94.8% of held-out SSv2 text-only activation energy and 77.8%–83.9% of text-only energy on all six unseen shifted benchmarks, compared to ~7% for a random subspace of equal rank.

**2. Per-Step LoRA Orthogonal Projection: preventing shortcut formation at the update**

From $U_{1}^{l}$, VETO defines the orthogonal-complement projector $P^{l} = I - U_{1}^{l}(U_{1}^{l})^{\top}$ and applies it to the input side of the LoRA update $\Delta W^{l} = B^{l} A^{l}$. After every optimizer step, the down-projection factor is updated via a single right-multiplication $A^{l} \leftarrow A^{l} P^{l}$, enforcing exact invariance on the calibrated subspace:

$$\big(W^{l} + \Delta W^{l} P^{l}\big)\,\mathbf{u} = W^{l}\,\mathbf{u}, \qquad \forall\,\mathbf{u} \in \mathrm{span}(U_{1}^{l})$$

This update-level constraint achieves three properties simultaneously. First, it is preventive rather than corrective: shortcut directions are unreachable from the first gradient step, and AdamW optimizer moments need not be projected because idempotency zeros out any subspace leakage on the weights at the very next step (keeping $\|A^{l} U_{1}^{l}\|_{F}/\|A^{l}\|_{F}$ at numerical zero throughout training, vs. 0.34 under SFT). Second, because only $\Delta W^{l}$ is constrained while $W^{l}$ stays intact, the base model's valid language priors are preserved and only newly induced fine-tuning shortcuts are blocked. Third, visual evidence retains a clear pathway: when video tokens are present, cross-modal attention shifts text-position activations outside $U_{1}^{l}$ (energy inside $U_{1}^{l}$ drops from 0.950 to 0.879 overall and to 0.851 at the attention output projection `o`), leaving the orthogonal complement free for video-grounded learning.

### Loss & Training
VETO uses the exact same cross-entropy objective and fine-tuning recipe as standard SFT, introducing only the energy threshold $\rho = 0.95$. Models are trained on 56,522 blind-filtered SSv2 items (after holding out 400 calibration items) with 16 frames per video ($\le 360 \times 420$ resolution), rank-16 LoRA ($\alpha = 32$, dropout 0.05) on `q, k, v, o, gate, up`, AdamW (lr $10^{-4}$, weight decay 0.01), cosine schedule with 10% warm-up, effective batch size 8, bf16 precision, and up to 10 epochs with early stopping (patience 3) on a disjoint 200-item selection split. All reported metrics average over three seeds on a single NVIDIA B200 GPU. One-off calibration takes 0.03 GPU-h, and one training epoch takes 4.67 GPU-h versus 4.40 GPU-h for SFT (1.06x), dramatically cheaper than LMH (5.05x) and mDPO (3.18x).

## Key Experimental Results

### Main Results
On Qwen2.5-VL-7B, the table below compares full-input accuracy (Acc., %) and text-only accuracy gain over the base model (Text $\Delta$, lower means stronger shortcut suppression) on the SSv2 test split (7,816 items) and six unseen blind-filtered benchmarks under distribution shift:

| Dataset | Metric | Base | SFT | VETO (Ours) | VETO vs. SFT |
|---------|--------|------|-----|-------------|--------------|
| SSv2 (in-dist.) | Acc. / Text $\Delta$ | 49.1 / – | 89.6 / +30.5 | 89.2 / **+6.0** | -0.4 / **-24.5** |
| Perception Test | Acc. / Text $\Delta$ | 61.1 / – | 61.1 / +17.0 | **64.3** / **+4.9** | **+3.2** / **-12.1** |
| Vinoground | Acc. / Text $\Delta$ | 55.9 / – | 63.5 / +13.5 | **66.9** / **+7.7** | **+3.4** / **-5.8** |
| AoTBench | Acc. / Text $\Delta$ | 41.3 / – | 53.1 / +10.9 | **55.2** / **+5.6** | **+2.1** / **-5.3** |
| MVBench | Acc. / Text $\Delta$ | 58.0 / – | 56.5 / +7.8 | **58.0** / **+3.5** | **+1.5** / **-4.3** |
| TVBench | Acc. / Text $\Delta$ | 42.4 / – | 44.3 / +7.6 | **46.4** / **+3.0** | **+2.1** / **-4.6** |
| TempCompass | Acc. / Text $\Delta$ | 64.0 / – | 65.8 / +4.0 | **67.6** / **+2.4** | **+1.8** / **-1.6** |

The same pattern holds across all six additional backbones (Qwen2.5-VL-3B/32B, Qwen3-VL-8B, LLaVA-OneVision-7B, Molmo2-O-7B, Gemma4-E2B) and when fine-tuning on two free-form option datasets (NExT-QA and STAR): on STAR, VETO reaches 70.9% accuracy (vs. 70.5% for SFT) while slashing Text $\Delta$ from +11.6 down to +1.3.

### Ablation Study
Comparing data-, loss-, and update-level alternatives alongside VETO's $\rho$ threshold and projection timing on the SSv2 evaluation split (Qwen2.5-VL-7B):

| Config / Method | Category | Acc. (%) | Text $\Delta$ ($\downarrow$) | Train Cost | Note |
|-----------------|----------|----------|------------------------------|------------|------|
| SFT (baseline) | Baseline | 89.6 | +30.5 | 1.00x | High full accuracy, but text-only accuracy doubles chance |
| Reshuffled options | Data | 89.4 | +30.2 | 1.00x | Removing position bias barely affects the shortcut |
| LMH | Loss | 83.4 | +13.3 | 5.05x | Needs separate bias model; drops 6.2% accuracy |
| mDPO | Loss | 87.0 | +26.1 | 3.18x | Weak suppression and -2.6% accuracy |
| Random subspace | Update | 89.6 | +30.4 | 1.06x | Same-rank random projection fails; calibrated directions matter |
| VETO ($\rho=0.90$) | Threshold | 88.6 | +12.9 | 1.06x | Closes 3.0% of input space; partial suppression |
| **VETO ($\rho=0.95$)** | **Default** | **89.2** | **+6.0** | **1.06x** | **Closes 7.0% of space; text-only accuracy returns to chance (25.3%)** |
| VETO ($\rho=0.99$) | Threshold | 89.5 | +1.1 | 1.06x | Closes 25.9% of space; near-complete suppression without accuracy loss |
| Project at init. only | Timing | 88.7 | +30.0 | 1.00x | Updates drift back into the subspace during training |
| Project after training | Timing | 82.4 | +2.4 | 1.00x | Post-hoc removal discards learned capability (-7.2% Acc.) |

### Key Findings
- **Calibrated directions and per-step enforcement are both essential**: A random subspace of identical rank leaves both accuracy (89.6%) and shortcut growth (+30.4) untouched, confirming that directional alignment with text-only activations drives the effect. Projecting only at initialization lets subspace leakage rebound to 0.20 after epoch 1 and 0.30 by epoch 4, whereas projecting once after training costs 7.2 points of accuracy—showing that continuous per-step projection is necessary to prevent rather than amputate shortcut learning.
- **Stronger $\rho$ suppresses more shortcut without hurting accuracy**: Increasing $\rho$ from 0.90 to 0.99 monotonically reduces Text $\Delta$ from +12.9 to +1.1 while keeping full-input accuracy within seed variation (88.6%–89.5%). The authors pick $\rho = 0.95$ as the knee of the spectrum where 95% of text-only energy fits inside just 7.0% of input dimensions before the retained rank jumps to 25.9% at $\rho = 0.99$.
- **Mechanistic probes confirm video-grounded decisions**: Under text-only inputs, SFT's hidden states drift progressively with depth and its option entropy collapses to 16% of maximum on SSv2 and 33% on Perception Test (meaning the model already commits without seeing the video, leaving the video to resolve only 14% and 19% of uncertainty). Under VETO, text-only hidden states track the base model across all layers and option entropy stays high (68% and 81%) until the video arrives and resolves 66% and 63% of uncertainty. Blocking text-to-video attention at inference confirms this: SFT retains 45.7% of its correct Perception Test answers without reading the video, whereas VETO drops to 26.3%, matching the base model (25.2%).

## Highlights & Insights
- **Reframing debiasing from bias definition to activation geometry**: Rather than guessing which surface linguistic patterns constitute shortcuts, VETO captures the entire subspace where the base model reads text alone, eliminating dataset-specific heuristics.
- **Near-free drop-in integration via uncentered moments and idempotent LoRA projection**: Keeping the second-moment matrix uncentered covers the text mean direction, while right-multiplying the low-rank $A$ matrix after each step avoids modifying optimizer states or full weight gradients, adding only 6% overhead over SFT.
- **Broad transferability across multimodal fine-tuning**: The same calibrate-then-project principle can transfer directly to image VQA, audio-language models, or multi-sensor embodied agents whenever a dominant text or state modality threatens to drown out perceptual evidence during fine-tuning.

## Limitations & Future Work
- **Shortcut measurement is restricted to multiple-choice QA**: While VETO itself applies to any generative SFT setup, directly measuring text-only shortcut accuracy and option entropy relies on multiple-choice formats; quantifying shortcuts in open-ended video generation remains open.
- **Indiscriminate blocking of valid new text-only skills**: Within $\mathrm{span}(U_{1}^{l})$, hard orthogonal projection blocks all new text-only adaptation, including potentially desirable format following or pure-text reasoning updates; softer or layer-selective constraints may be needed when tasks require joint textual and visual adaptation.
- **Scope of adapters and pre-existing base priors**: VETO is instantiated on LoRA's input factor and intentionally leaves base weights untouched—so it cannot remove language biases already baked into pretraining—and extending it to full fine-tuning, other PEFT modules, or RL post-training updates is left for future work.

## Related Work & Insights
- **vs. Data filtering and loss-level debiasing (RUBi, LMH, mDPO)**: Prior debiasing methods either remove predefined dataset biases or penalize text-only confidence through auxiliary bias models or preference losses, incurring 3x–5x training cost and noticeable accuracy drops; VETO intervenes directly on the parameter update with no shortcut definition and minimal overhead (1.06x).
- **vs. Inference-time contrastive decoding (VCD)**: VCD contrasts logits between original and noised frames at decoding time, leaving the underlying shortcut weights intact and providing no gain on SSv2 (Appendix Table F); VETO prevents shortcut formation during training and is orthogonal to decoding tricks.
- **vs. Null-space projection in continual learning and model editing (InfLoRA, AlphaEdit)**: Those methods project updates onto the null space of prior features to preserve existing capabilities; VETO repurposes the same mathematical tool in reverse—turning a preservation constraint into a preventive barrier against unwanted shortcut pathways.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elevates shortcut mitigation from data/loss heuristics to an elegant geometric constraint on LoRA updates.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans seven VideoLLMs, six shifted benchmarks, competing intervention paradigms, three mechanistic probes, extra training datasets, and wall-clock cost analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, disciplined presentation where empirical diagnosis, geometric derivation, and mechanistic verification reinforce one another cleanly.
- Value: ⭐⭐⭐⭐⭐ Practically plug-and-play for existing LoRA fine-tuning pipelines with negligible overhead and clear OOD generalization gains.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Map the Flow: Revealing Hidden Pathways of Information in VideoLLMs](../../ICLR2026/video_understanding/map_the_flow_revealing_hidden_pathways_of_information_in_videollms.md)
- [\[NeurIPS 2025\] TempSamp-R1: Effective Temporal Sampling with Reinforcement Fine-Tuning for Video LLMs](../../NeurIPS2025/video_understanding/tempsampr1_effective_temporal_sampling_with_reinforcement_fi.md)
- [\[CVPR 2026\] Learning to Refuse: Refusal-Aware Reinforcement Fine-Tuning for Hard-Irrelevant Queries in Video Temporal Grounding](../../CVPR2026/video_understanding/learning_to_refuse_refusal-aware_reinforcement_fine-tuning_for_hard-irrelevant_q.md)
- [\[ICML 2026\] ProAct-VL: A Proactive VideoLLM for Real-Time AI Companions](../../ICML2026/video_understanding/proact-vl_a_proactive_videollm_for_real-time_ai_companions.md)
- [\[CVPR 2026\] Fine-VAD: Towards Fine-Grained Video Anomaly Detection via Progressive Cross-Granularity Learning](../../CVPR2026/video_understanding/fine-vad_towards_fine-grained_video_anomaly_detection_via_progressive_cross-gran.md)

</div>

<!-- RELATED:END -->

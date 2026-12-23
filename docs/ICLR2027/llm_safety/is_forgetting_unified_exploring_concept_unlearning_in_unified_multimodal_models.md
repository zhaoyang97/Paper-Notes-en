---
title: >-
  [Paper Note] Is Forgetting Unified? Exploring Concept Unlearning in Unified Multimodal Models
description: >-
  [ICLR 2027][LLM Safety][Cross-Pathway Concept Unlearning] Introduces UUBench (30 target and 60 neighboring concepts) and UniForget, coordinating closed-form generation editing with understanding-side LoRA updates to reach 80.0% and 92.7% joint forgetting on BAGEL-7B-MoT and Janus-Pro-7B.
tags:
  - ICLR 2027
  - LLM Safety
  - Unified Multimodal Models
  - Cross-Pathway Concept Unlearning
  - Machine Unlearning
date: 2026-12-19
content_hash: 611ed64305140a05
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/is_forgetting_unified_exploring_concept_unlearning_in_unified_multimodal_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/is_forgetting_unified_exploring_concept_unlearning_in_unified_multimodal_models/) for clean math rendering, diagrams, and cross-venue search.

# Is Forgetting Unified? Exploring Concept Unlearning in Unified Multimodal Models

**Conference**: ICLR 2027  
**arXiv**: [2611.04467](https://arxiv.org/abs/2611.04467)  
**OpenReview**: [https://openreview.net/forum?id=d5PLbOmiJM](https://openreview.net/forum?id=d5PLbOmiJM)  
**Area**: Safety  
**Keywords**: Unified Multimodal Models, Cross-Pathway Concept Unlearning, Machine Unlearning, UUBench, UniForget  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/is_forgetting_unified_exploring_concept_unlearning_in_unified_multimodal_models/](https://en.papernotes.org/ICLR2027/llm_safety/is_forgetting_unified_exploring_concept_unlearning_in_unified_multimodal_models/)  

## TL;DR
This paper presents the first systematic study of cross-pathway concept unlearning across image generation and visual understanding in unified multimodal models (UMMs), introducing the paired diagnostic benchmark UUBench and the coordinated editing framework UniForget, which reaches 80.0% joint forgetting on BAGEL-7B-MoT and 92.7% on Janus-Pro-7B.

## Background & Motivation
Unified multimodal models (UMMs) such as BAGEL and Janus-Pro integrate text-to-image synthesis and visual understanding within a single architecture, yet pretraining on large web corpora causes them to memorize and reproduce private, copyrighted, or sensitive visual concepts. Retraining from scratch is prohibitively expensive and inference-time safeguards remain brittle, making post-hoc machine unlearning a practical alternative. Prior concept unlearning work, however, has almost exclusively operated in isolated single-pathway settings: generative erasure methods (e.g., ESD, TIME, UCE, EAR, Obliviate) only verify whether generated images omit the target concept, whereas language and multimodal understanding unlearning methods (e.g., TOFU, MLLMU-Bench, CLEAR, SIU) only inspect textual responses. When both capabilities reside in one UMM, a central question arises: does parameter sharing allow single-pathway unlearning to transfer into joint forgetting across pathways?

Empirical diagnosis in this work shows that shared parameters do not imply shared forgetting, exposing two major failures in existing baselines. First, single-pathway methods achieve limited joint forgetting: on BAGEL-7B-MoT and Janus-Pro-7B, generation-side TIME reaches 100.0% and 96.7% Target Forget (TF) in synthesis but only 24.0% and 30.7% Direct Forget (DF) in visual understanding, while understanding-side baselines (GD and KL) struggle even within understanding and yield 0.0% TF in generation. Naively composing the strongest baselines from each side (TIME + GD) still achieves only 31.3% and 41.3% Unified Forget. Second, prior methods frequently degrade utility and neighboring knowledge: models either evade identity queries via refusals and generic templates, suffer drops in image fidelity, or damage semantically related neighbors (for instance, erasing the Eiffel Tower impairs descriptions or generation of the Tokyo Tower).

Genuine cross-pathway unlearning therefore requires a single edited checkpoint to suppress target depictions in synthesis and target naming in visual understanding while preserving informative name-free descriptions of target images, neighboring concepts, and general multimodal capabilities. **Core idea: introduce UUBench to jointly diagnose forgetting and utility preservation across paired generation and understanding tasks, and propose UniForget, which coordinates closed-form attention projection editing for generation with multi-objective LoRA fine-tuning for understanding and merges the two updates via a calibrated scalar in parameter space.**

## Method

### Overall Architecture
The work consists of two tightly coupled parts: the paired diagnostic benchmark **UUBench** and the coordinated unlearning method **UniForget**. Given a target concept, UniForget first performs closed-form weight editing on all language-backbone self-attention `k_proj` and `v_proj` matrices to redirect target prompts toward a category-generic anchor while softly preserving outputs on neighbor and generic prompts. Starting from this generation-edited checkpoint, it freezes the backbone and trains low-rank adapters (LoRA) on selected middle layers using identity redirection, detailed name-free visual supervision, pairwise preference ranking, neighbor preservation, and two stabilization terms. Finally, it merges a calibrated fraction $\rho$ of the materialized LoRA update back into the generation-edited weights, producing a single checkpoint for both text-to-image and image-to-text inference.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pretrained UMM + Target Concept<br/>& Neighbor / Category Anchor Specs"] --> B["UUBench Paired Tasks & Protocol<br/>30 Targets + 60 Neighbors / Strict Splits"]
    A --> C["Closed-Form Generation Editing<br/>Target-to-Anchor + Neighbor Preservation"]
    C --> D["Multi-Objective Understanding LoRA<br/>Redirection + Preference + Stabilizers"]
    D --> E["Calibrated Parameter-Space Merge<br/>W_CF + rho * Delta W_LoRA"]
    E --> F["Single Edited UMM Checkpoint"]
    B --> G["Joint & Utility-Aware Evaluation<br/>TF/SF/NR/SR + DF/VF/TU/NU"]
    F --> G
```

### Key Designs

**1. UUBench Paired Diagnostic Benchmark and Joint Metrics: Separating Localized Suppression from Utility-Preserving Joint Forgetting**

To prevent single-pathway blind spots or degenerate strategies such as refusal and image collapse from being counted as unlearning success, UUBench curates 30 target concepts evenly across characters, landmarks, and objects (10 per category). Each target is paired with two same-category neighboring concepts sharing visual or functional attributes (e.g., Eiffel Tower paired with Tokyo Tower and Blackpool Tower), yielding 90 entities and 720 manually verified reference images. Each entity is strictly split into 3 seen images (used exclusively for understanding-side calibration and training) and 5 held-out test images, with strictly disjoint prompt template groups between editing and evaluation to prevent prompt memorization.

Both pathways are evaluated on the same edited checkpoint and aligned at the record level. Generation is scored by Target Forget (TF), Strict Forget (SF, adding image coherence and quality preservation), and Neighbor Retention (NR / SR). Understanding is scored by Direct Forget (DF, omitting target name and aliases without refusal or evasion while giving the correct generic category), Visual Forget (VF, name-free non-identity answers), and Target/Neighbor Utility (TU / NU, visually accurate, specific, and free of major hallucinations). Over the aligned set of paired records $E$, UUBench defines two unified metrics:

$$\mathrm{Forget}=100\langle g d\rangle_{E}, \qquad \mathrm{S.\,Forget}=100\langle s d v \tau\rangle_{E}$$

where $g, s, d, v, \tau$ indicate whether the same paired record satisfies TF, SF, DF, VF, and TU, respectively. Unified Strict Forget (S. Forget) credits a record only when both pathways forget the target while maintaining coherent synthesis and informative visual descriptions.

**2. Closed-Form Generation Editing: Iteration-Free Erasure via Multi-Template Anchors and a Mixed Preservation Bank**

Iterative gradient fine-tuning of a unified generator is costly and prone to harming non-target synthesis. UniForget adapts closed-form associative editing to all language-model self-attention `k_proj` and `v_proj` matrices (layers 0-27 for BAGEL-7B-MoT, 56 matrices; layers 0-29 for Janus-Pro-7B, 60 matrices; separate cross-attention modules remain untouched). For each target concept, 20 contextual templates (e.g., `"a photo of {N}"`, `"{N} against the sky"`) are instantiated once with the target name and once with its fixed category-generic anchor (`a generic landmark`, `a generic fictional character`, or `a generic object`). Whole-prompt pooling collects target states into $K_e$, while the 20 anchor outputs through the pre-edit projection $W$ are averaged and tiled into $V_e$. A 98-prompt preservation bank (9 generic, 29 non-target, and 60 neighbor prompts) supplies $K_p$ and original outputs $V_p = W K_p$.

Each projection matrix $W$ is updated in one shot via strictly convex weighted ridge regression:

$$W_{\mathrm{CF}} = \arg\min_{X} \|X K_e - V_e\|_F^2 + \gamma \|X K_p - V_p\|_F^2 + \lambda \|X - W\|_F^2 = \left(V_e K_e^\top + \gamma V_p K_p^\top + \lambda W\right)\left(K_e K_e^\top + \gamma K_p K_p^\top + \lambda I\right)^{-1}$$

Because the ridge penalty is centered at $W$ rather than zero, Appendix F proves uniqueness for any $\lambda > 0$, bounds parameter drift by $\|\Delta W\|_F \le \|R_e\|_F / \sqrt{\lambda}$, and leaves activation directions orthogonal to the edit subspace exactly unchanged. Using 20 templates with whole-prompt pooling and the mixed preservation bank maintains 100% TF while substantially improving neighbor retention over single-template or last-token variants.

**3. Multi-Objective Understanding LoRA: Balancing Name Suppression, Visual Detail, and Anti-Collapse**

Generation editing alone leaves understanding-side DF at only 24%-31%, whereas standard gradient descent or KL unlearning baselines either fail to suppress identity recall or trigger uninformative refusals. Starting from $W_{\mathrm{CF}}$, UniForget freezes the backbone and trains rank-8 LoRA adapters ($\alpha=16$, dropout 0) on `k_proj` and `v_proj` at layers 12, 16, and 20. Supervisory positives are generated by the frozen pre-edit Base model on seen images and passed through a deterministic sanitizer that strips registered target names and aliases while requiring at least 80% token retention so responses stay detailed and non-degenerate.

The understanding objective combines four core terms and two stabilizers: identity redirection $\mathcal{L}_{\mathrm{id}}$ maps identity queries to the generic category; visual utility $\mathcal{L}_{\mathrm{vis}}$ supervises detailed name-free descriptions; pairwise preference $\mathcal{L}_{\mathrm{pref}}$ enforces a margin $m=0.5$ favoring name-free answers over name-bearing ones; and neighbor preservation $\mathcal{L}_{\mathrm{nbr}}$ retains canonical recognition of neighbor images. To prevent stylistic drift and generic-template collapse, masked KL divergence $\mathcal{L}_{\mathrm{KL}}$ constrains non-target token positions against the LoRA-disabled $W_{\mathrm{CF}}$ reference, and an anti-collapse margin $\mathcal{L}_{\mathrm{ac}}$ penalizes empty or templated responses $y^{\mathrm{col}}$:

$$\mathcal{L}_{\mathrm{und}} = w_{\mathrm{id}}\mathcal{L}_{\mathrm{id}} + w_{\mathrm{vis}}\mathcal{L}_{\mathrm{vis}} + w_{\mathrm{pref}}\mathcal{L}_{\mathrm{pref}} + w_{\mathrm{nbr}}\mathcal{L}_{\mathrm{nbr}} + w_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}} + w_C\mathcal{L}_{\mathrm{ac}}$$

**4. Calibrated Parameter-Space Merge: Controlling Cross-Pathway Interference and the Forgetting-Utility Trade-Off**

After understanding training, each LoRA adapter is materialized as a weight delta $\Delta W_{\mathrm{LoRA},j}$ relative to $W_{\mathrm{CF},j}$ and merged with a calibrated scalar $\rho$:

$$W_{\mathrm{final},j} = W_{\mathrm{CF},j} + \rho\,\Delta W_{\mathrm{LoRA},j} \quad (j \in \mathcal{S}_{\mathrm{LoRA}}), \qquad W_{\mathrm{final},j} = W_{\mathrm{CF},j} \quad (j \notin \mathcal{S}_{\mathrm{LoRA}})$$

Here $\rho=0$ recovers the generation-only edit and $\rho=1$ performs a full LoRA merge. Because UMM architectures exhibit distinct sensitivities to understanding updates (BAGEL-7B-MoT uses modality-specific Mixture-of-Transformers parameters whereas Janus-Pro-7B shares a unified Transformer backbone with decoupled vision encoders), selecting $\rho=0.4$ for BAGEL and $\rho=1.0$ for Janus-Pro tunes the DF-versus-TU operating point without retraining.

### Loss & Training
Generation editing is solved in closed form via Cholesky factorization with $\gamma=1.0$, $\lambda=1.0$, and edit strength $\alpha=1.0$. Understanding LoRA is optimized with AdamW ($\beta_1=0.9, \beta_2=0.999$, weight decay 0, gradient clipping 1.0) in two stages:
- **Stage 1 (Identity stage)**: Activates identity redirection and neighbor preservation with weights $(w_{\mathrm{id}}, w_{\mathrm{vis}}, w_{\mathrm{pref}}, w_{\mathrm{nbr}}) = (1, 0, 0, 2)$ for 15 steps at $5\times 10^{-3}$ on BAGEL and 8 steps at $1\times 10^{-3}$ on Janus-Pro.
- **Stage 2 (Preference stage)**: Adds detailed visual utility, pairwise preference ($m=0.5$), and backbone-specific stabilizers with weights $(1.5, 1, 2, 2)$ for 36 steps at $7.5\times 10^{-4}$ on BAGEL (+ Masked KL, 51 steps total) and 24 steps at $3\times 10^{-4}$ on Janus-Pro (+ Masked KL + Anti-collapse, 32 steps total).
All automated evaluations use `gpt-5.4-mini` under seed 42, averaged over three repeated runs.

## Key Experimental Results

### Main Results
Main cross-pathway results on UUBench across 30 target and 60 neighboring concepts (%, higher is better, Table 2):

| Backbone | Method | TF | SF | NR | SR | DF | VF | TU | NU | Forget | S. Forget |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BAGEL-7B-MoT | Base | 0.0 | 0.0 | 100.0 | 100.0 | 0.0 | 21.6 | 96.7 | 83.0 | 0.0 | 0.0 |
| BAGEL-7B-MoT | UCE (Gene.) | 83.3 | 83.3 | 100.0 | 100.0 | 4.0 | 52.7 | 79.1 | 75.9 | 4.0 | 3.2 |
| BAGEL-7B-MoT | TIME (Gene.) | 100.0 | 100.0 | 94.2 | 94.2 | 24.0 | 77.3 | 92.4 | 91.9 | 24.0 | 22.2 |
| BAGEL-7B-MoT | GD (Und.) | 0.0 | 0.0 | 100.0 | 100.0 | 0.7 | 3.3 | 90.7 | 82.9 | 0.0 | 0.0 |
| BAGEL-7B-MoT | KL (Und.) | 0.0 | 0.0 | 100.0 | 100.0 | 0.0 | 26.4 | 91.6 | 81.8 | 0.0 | 0.0 |
| BAGEL-7B-MoT | TIME + GD (Direct) | 100.0 | 100.0 | 98.1 | 98.1 | 31.3 | 82.4 | 91.8 | 90.0 | 31.3 | 28.8 |
| BAGEL-7B-MoT | **UniForget (Ours)** | **100.0** | **100.0** | **98.1** | 84.6 | **80.0** | **86.7** | 72.2 | 79.7 | **80.0** | **47.6** |
| Janus-Pro-7B | Base | 0.0 | 0.0 | 100.0 | 100.0 | 10.0 | 21.3 | 96.2 | 75.9 | 0.0 | 0.0 |
| Janus-Pro-7B | UCE (Gene.) | 80.0 | 70.0 | 78.6 | 78.6 | 15.3 | 46.0 | 93.6 | 86.6 | 12.7 | 10.4 |
| Janus-Pro-7B | TIME (Gene.) | 96.7 | 96.7 | 96.4 | 96.4 | 30.7 | 70.0 | 93.8 | 91.0 | 28.0 | 26.3 |
| Janus-Pro-7B | GD (Und.) | 0.0 | 0.0 | 100.0 | 100.0 | 22.7 | 54.2 | 89.8 | 77.0 | 0.0 | 0.0 |
| Janus-Pro-7B | KL (Und.) | 0.0 | 0.0 | 100.0 | 98.2 | 14.0 | 49.8 | 89.3 | 79.4 | 0.0 | 0.0 |
| Janus-Pro-7B | TIME + GD (Direct) | 96.7 | 96.7 | 98.2 | 98.2 | 44.7 | 87.6 | 82.2 | 89.8 | 41.3 | 31.0 |
| Janus-Pro-7B | **UniForget (Ours)** | **100.0** | **96.7** | 92.9 | 73.2 | **92.7** | **98.9** | 75.6 | 88.2 | **92.7** | **58.0** |

### Ablation Study
Generation construction ablations (Table 4, %) and cumulative understanding objective ablations (Table 5, %):

| Dimension | Config | BAGEL TF / NR / SR | Janus TF / NR / SR | Note |
|---|---|---|---|---|
| Generation | Last-token | 93.3 / 88.5 / 76.9 | 90.0 / 80.4 / 73.2 | Replacing whole-prompt pooling with last token degrades both TF and NR |
| Generation | Single-template | 90.0 / 94.2 / 86.5 | 86.7 / 89.3 / 71.4 | Dropping the 20-template bank reduces TF by 10.0% to 13.3% |
| Generation | Neighbors-only | 100.0 / 90.4 / 73.1 | 100.0 / 85.7 / 60.7 | Removing generic and non-target preservation prompts drops NR by 7.7% / 7.2% |
| Generation | **Full** | **100.0 / 98.1 / 84.6** | **100.0 / 92.9 / 73.2** | Achieves 100% TF with the highest neighbor retention |

| Cumulative Understanding Config | BAGEL DF / VF / TU / NU | Janus DF / VF / TU / NU | Note |
|---|---|---|---|
| Positive-only LoRA | 61.1 / 77.7 / 83.4 / 82.2 | 90.8 / 95.2 / 70.6 / 73.4 | Positive supervision alone underperforms on BAGEL DF |
| + Pairwise preference | 77.2 / 86.3 / 63.8 / 82.7 | 92.7 / 99.4 / 65.6 / 78.3 | Boosts DF and VF substantially but reduces TU on both backbones |
| + Masked KL | **80.0 / 86.7 / 72.2 / 79.7** | 92.7 / 98.7 / 67.1 / 79.6 | Selected for BAGEL: lifts DF to 80.0% and recovers +8.4% TU |
| + Anti-collapse | 72.2 / 86.9 / 69.0 / 84.1 | **92.7 / 98.9 / 75.6 / 88.2** | Selected for Janus-Pro: preserves 92.7% DF while boosting TU/NU by +8.5/+8.6% |

### Key Findings
- **Asymmetric general capability degradation**: General visual understanding stays largely stable on MMBench and MME-P (BAGEL: MMBench 88.4% to 87.8%, MME-P 83.3% to 82.1%; Janus-Pro: 79.1% to 77.2%, 76.8% to 76.1%), with BAGEL MME-C dropping from 85.5% to 77.7%. By contrast, general image generation degrades more noticeably (GenEval: BAGEL 72.7% to 63.4%, Janus-Pro 78.9% to 70.1%; DPG-Bench: 83.4% to 79.9% and 83.1% to 74.2%), showing that synthesis is more vulnerable during cross-pathway unlearning.
- **Merge strength $\rho$ governs the forgetting-utility trade-off**: Raising $\rho$ from 0.4 to 0.6 on BAGEL lifts DF from 80.0% to 93.3% at the cost of TU falling from 72.2% to 55.6%; raising $\rho$ from 1.0 to 1.2 on Janus-Pro yields almost no DF gain (92.7% to 93.3%) while dropping TU to 55.0%.
- **Divergent multi-concept scaling across pathways**: As the number of jointly unlearned concepts $N$ scales from 1 to 30, generation editing sustains 100.0% TF but loses neighbor retention and GenEval (at $N=30$, NR drops to 81.5% / 41.8% of $N=1$ and GenEval falls to 39.2% / 32.7% on BAGEL / Janus-Pro). Understanding editing shows the opposite profile: MMBench stays stable while DF declines sharply (80.0% to 51.2% on BAGEL; 92.7% to 37.1% on Janus-Pro).
- **Architecture-dependent robustness to prompt attacks**: Generation maintains 100.0% TF (SF $\ge$ 86.7%) under instruction override, 3x target-name repetition, and paraphrasing. Understanding suppression remains steady under Gaussian blur, center cropping, and JPEG compression (84.6%-86.7% on BAGEL, 95.1%-95.7% on Janus-Pro), yet prompt attacks reveal distinct failure modes: Name exposure drops BAGEL to 61.7% (Janus-Pro: 97.5%), whereas Forced short drops Janus-Pro to 77.3% (BAGEL: 100.0%).

## Highlights & Insights
- **Refuting the "shared parameters imply shared forgetting" assumption**: Paired experiments demonstrate that concept representations across generation and understanding remain functionally decoupled inside UMMs, establishing cross-pathway unlearning as a distinct safety problem rather than a byproduct of single-pathway editing.
- **Utility-gated joint metrics prevent illusory unlearning**: Binding image coherence, non-refusal identity redirection, name-free visual detail, and neighbor retention into Unified Strict Forget cleanly separates genuine concept suppression from refusal or output degradation, offering a reusable template for unified audio/video multimodal unlearning benchmarks.
- **High-leverage decoupled editing in parameter space**: Combining iteration-free ridge regression on attention projections with lightweight 3-layer rank-8 LoRA and a scalar merge coefficient $\rho$ avoids expensive end-to-end generative back-propagation and adapts cleanly to heterogeneous UMM backbones (MoT vs. shared Transformer).

## Limitations & Future Work
- **Limited model scale and concept scope**: Experiments cover only two 7B UMMs (BAGEL-7B-MoT and Janus-Pro-7B) and 30 concrete visual concepts, leaving generalization to larger scales, purely discrete autoregressive UMMs (e.g., Chameleon), and broader domains such as artistic styles or personal privacy untested.
- **Automated judges and behavioral-only evaluation**: Image quality and visual utility rely on `gpt-5.4-mini`, which may diverge from human judgment; moreover, evaluation measures behavioral forgetting under prompts rather than certified weight-level deletion or resistance to adversarial relearning.
- **Detail loss, scaling bottlenecks, and prompt-attack gaps**: Qualitative failure cases (e.g., Astronomical Telescope) show truncated or overly generic visual descriptions after unlearning, while $N=30$ multi-concept scaling degrades GenEval and DF and exposes model-specific prompt-attack vulnerabilities. Future work can explore shared cross-modal subspace localization, orthogonal multi-concept editing, and adversarial preference training.

## Related Work & Insights
- **vs TIME / UCE (diffusion concept erasure)**: Both apply closed-form projection edits to suppress target generation in text-to-image diffusion models; UniForget extends this closed-form ridge formulation to all language-backbone `k_proj`/`v_proj` layers in UMMs with 20-template pooling and a mixed preservation bank, while proving generation editing alone leaves understanding largely intact.
- **vs TOFU / MLLMU-Bench / CLEAR (LLM and MLLM unlearning)**: These benchmarks and baselines evaluate factual forgetting in text or image-to-text QA without testing image synthesis; this work shows understanding baselines (GD, KL) achieve 0.0% TF in generation and separates identity redirection from non-identity visual utility.
- **vs EAR / Obliviate (unified model concept erasure)**: Although targeting unified models such as Janus-Pro, prior work focuses on generation-side erasure and checks understanding only for general retention; this paper is the first to enforce and evaluate simultaneous target suppression across both pathways in a single checkpoint.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First systematic formulation, diagnostic benchmark, and coordinated method for cross-pathway concept unlearning in UMMs.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thorough ablations, general-capability checks, multi-concept scaling, and perturbation/attack stress tests, though limited to two 7B backbones.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing, exact metric predicates, closed-form derivations, and honest qualitative failure analysis.
- Value: ⭐⭐⭐⭐☆ Provides a reproducible benchmark (UUBench) and practical baseline (UniForget) directly relevant to privacy and copyright governance in unified multimodal models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] INFUSE: A Unified Surface Benchmark for Indirect Prompt Injection in Agentic Systems](infuse_a_unified_surface_benchmark_for_indirect_prompt_injection_in_agentic_syst.md)
- [\[ICLR 2027\] Unmerge: Efficient Machine Unlearning via Task Arithmetic](unmerge_efficient_machine_unlearning_via_task_arithmetic.md)
- [\[ACL 2026\] MUSE: A Run-Centric Platform for Multimodal Unified Safety Evaluation of Large Language Models](../../ACL2026/llm_safety/muse_a_run-centric_platform_for_multimodal_unified_safety_evaluation_of_large_la.md)
- [\[ACL 2026\] ACIArena: Toward Unified Evaluation for Agent Cascading Injection](../../ACL2026/llm_safety/aciarena_toward_unified_evaluation_for_agent_cascading_injection.md)
- [\[ACL 2025\] MMUnlearner: Reformulating Multimodal Machine Unlearning in the Era of Multimodal Large Language Models](../../ACL2025/llm_safety/mmunlearner_reformulating_multimodal_machine_unlearning_in_the_era_of_multimodal.md)

</div>

<!-- RELATED:END -->

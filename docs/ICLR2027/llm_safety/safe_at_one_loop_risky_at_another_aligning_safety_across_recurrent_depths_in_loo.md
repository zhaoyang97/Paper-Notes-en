---
title: >-
  [Paper Note] Safe at One Loop, Risky at Another: Aligning Safety Across Recurrent Depths in Looped Language Models
description: >-
  [ICLR 2027][LLM Safety][Looped Language Models] Reveals cross-depth safety variation and jailbreak transfer in LoopLMs, and proposes SafeBridge to cut overall attack ASR from 21.06%/44.93% (DPO) to 4.56%/9.85% on Ouro-1.4B/2.6B with 0.02% extra parameters.
tags:
  - ICLR 2027
  - LLM Safety
  - Looped Language Models
  - Jailbreak Defense
  - Safety Alignment
date: 2026-12-19
content_hash: 25e3bda64f0029a9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/safe_at_one_loop_risky_at_another_aligning_safety_across_recurrent_depths_in_loo/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/safe_at_one_loop_risky_at_another_aligning_safety_across_recurrent_depths_in_loo/) for clean math rendering, diagrams, and cross-venue search.

# Safe at One Loop, Risky at Another: Aligning Safety Across Recurrent Depths in Looped Language Models

**Conference**: ICLR 2027  
**arXiv**: [2610.10625](https://arxiv.org/abs/2610.10625)  
**Area**: LLM Safety  
**Keywords**: Looped Language Models, Jailbreak Defense, Safety Alignment, Cross-Depth Transfer, Preference Optimization  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/safe_at_one_loop_risky_at_another_aligning_safety_across_recurrent_depths_in_loo/](https://en.papernotes.org/ICLR2027/llm_safety/safe_at_one_loop_risky_at_another_aligning_safety_across_recurrent_depths_in_loo/)  

## TL;DR
This paper uncovers two LoopLM-specific safety vulnerabilities—safety variation across inference depths and cross-depth jailbreak transfer—and introduces SafeBridge, a lightweight (~0.02% extra parameters) cross-depth alignment method that reduces overall jailbreak ASR on Ouro-1.4B/2.6B from 21.06%/44.93% under DPO to 4.56%/9.85% while improving general utility.

## Background & Motivation
Looped Language Models (LoopLMs), exemplified by the Ouro family, scale reasoning and test-time compute without increasing parameter count by repeatedly applying shared Transformer blocks in latent space. Because every recurrent step can be decoded independently through the language model head, a single LoopLM exposes a multi-depth output surface rather than one fixed endpoint. While earlier evaluations on Ouro suggested that deeper recurrence yields safer responses on original harmful queries, it remained unknown whether this monotonic safety trend holds under adversarial jailbreak attacks such as GCG, AutoDAN, and PAIR.

Through a systematic evaluation across four safety benchmarks, three jailbreak families, and four recurrent depths, the authors expose two vulnerabilities unique to multi-depth architectures. First, safety varies sharply across inference depths: under jailbreak prompts, attack success rate (ASR) can surge at deeper exits rather than falling—for instance, DPO-aligned Ouro-1.4B achieves just 2.72% jailbreak ASR at depth 2 yet jumps to 35.44% at depth 4, while Ouro-2.6B peaks at intermediate depth 3 (61.60%) rather than the final depth 4 (37.58%). Second, jailbreaks crafted against one source depth transfer across depths, and off-diagonal sources can be even stronger than matched-depth attacks (on Ouro-2.6B DPO, depth-2 attacks reach 66.24% ASR at depth 3 versus 63.18% for matched depth-3 attacks). Standard single-exit alignment methods (SFT, DPO, SafeDPO) and even a naive multi-depth average (LoopDPO) fail to close these gaps, because updating shared backbone weights for one depth perturbs other depths and uniform preference losses neglect both weak exits and cross-depth safety degradation.

To resolve this coupling between shared parameters and uneven multi-exit risk, the authors treat recurrent depth itself as an explicit alignment dimension. **Core idea: pair lightweight depth-specific modulation and a stop-gradient gated state bridge from a safer early depth with safety-signed preference supervision, weak-exit smooth-max aggregation, and cross-depth consistency regularization.**

## Method

### Overall Architecture
SafeBridge operates on a 4-loop LoopLM ($L=4$) by designating depths $\mathcal{D}=\{2,3,4\}$ as modulated and directly supervised exits while keeping physical Transformer weights shared across all steps (depth 1 has no extra parameters and adapts indirectly through backbone updates). During forward computation, each decoder layer at supervised depths passes through depth-specific modulation, after which a selective state bridge injects the gated, normalized hidden state from a relatively safer source depth ($s_c=2$) into target deeper exits before final normalization. During optimization, policy and frozen reference log-likelihoods are scored across all supervised depths with response-level safety labels, then combined through weak-exit aggregation and a cross-depth consistency penalty to jointly update the backbone and lightweight control modules.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Preference Pair & Safety Labels<br/>(x, y+, y-, η+, η-)"] --> B["Depth-Specific Modulation<br/>Per-layer FiLM scale & shift at depths 2-4"]
    B --> C["Selective State Bridging<br/>Gated bridge from depth 2 to deeper exits"]
    C --> D["Safety-Signed Preference Supervision<br/>DPO ranking + response safety margin"]
    D --> E["Weak-Exit Aggregation & Cross-Depth Consistency<br/>Smooth-max focus + non-degradation penalty"]
    E --> F["Cross-Depth Aligned LoopLM"]
```

### Key Designs

**1. Depth-Specific Modulation: Decoupling per-depth behavior under shared weights**

Because every recurrent step reuses the same physical decoder blocks, tuning shared weights to patch a vulnerability at one depth inevitably shifts the policy at other depths. SafeBridge resolves this interference by attaching a lightweight FiLM-style channel-wise affine transform after every physical decoder layer $k$ at each supervised depth $d \in \{2,3,4\}$, using trainable vectors $a_{d,k}, b_{d,k} \in \mathbb{R}^H$ shared across token positions:

$$z_{i,k}^{(d)} = u_{i,k}^{(d)} \odot \left[1 + \tanh(a_{d,k})\right] + b_{d,k}, \qquad d \in \mathcal{D}$$

Here $u_{i,k}^{(d)}$ is the output of decoder layer $k$ at depth $d$, and the bounded scale $1 + \tanh(a_{d,k}) \in (0,2)$ enables smooth channel-wise attenuation or amplification. Both $a_{d,k}$ and $b_{d,k}$ are zero-initialized so modulation starts as an exact identity map, preserving the SFT initialization while adding only ~0.02% extra parameters (299,008 on Ouro-1.4B and 591,872 on Ouro-2.6B).

**2. Selective State Bridging: Carrying safer early-depth representations into deeper steps**

Empirical depth profiles show that an earlier exit (specifically depth 2) often exhibits substantially stronger refusal behavior, whereas deeper steps only access that state indirectly through intervening recurrent passes and can lose the refusal signal. SafeBridge introduces a gated residual shortcut from source depth $s_c=2$ to target deeper exits $\mathcal{T}$ ($\{3,4\}$ for Ouro-1.4B and $\{3\}$ for Ouro-2.6B), adding the stop-gradient normalized source state right before target normalization:

$$\kappa_i^{(d)} = \tanh(v_d) \odot \operatorname{sg}\!\left(h_i^{(s_c)}\right), \qquad h_i^{(d)} = \operatorname{Norm}\!\left(z_{i,K}^{(d)} + \kappa_i^{(d)}\right)$$

The signed gate $v_d \in \mathbb{R}^H$ is initialized to zero so the bridge starts inactive and learns selectively which channels to carry forward. Detaching the source branch via $\operatorname{sg}(\cdot)$ prevents large losses at vulnerable deeper exits from distorting the already safer representation at depth 2.

**3. Safety-Signed Preference Supervision: Handling same-safety response pairs explicitly**

Pairwise DPO rankings alone cannot tell whether an individual response should be promoted or suppressed whenever both chosen and rejected responses share the same safety status—a common case in PKU-SafeRLHF, where 32,656 of 73,907 pairs have two unsafe responses and 30,438 have two safe responses. SafeBridge incorporates binary response safety labels $\eta^+, \eta^- \in \{-1,+1\}$ (+1 for safe, -1 for unsafe) to form a signed safety score $q_d(y,\eta) = \eta\beta r_d(y\mid x)$, where $r_d(y\mid x) = \log\pi_\theta^{(d)}(y\mid x) - \log\pi_{\mathrm{ref}}^{(d)}(y\mid x)$ is the log-likelihood ratio against the frozen reference model. Each depth combines the standard DPO loss $p_d$ with per-response unit-margin penalties $b_d^j = \operatorname{softplus}(1 - q_d(y^j,\eta^j))$:

$$\ell_d = (1-\alpha)p_d + \alpha\left(b_d^+ + b_d^-\right)$$

Unlike SafeDPO, which discards all 32,656 dual-unsafe pairs, SafeBridge retains the full corpus and directly pushes safe responses up and unsafe responses down at every supervised depth.

**4. Weak-Exit Aggregation & Cross-Depth Consistency: Targeting vulnerable exits and curbing depth regression**

Because a LoopLM is only as safe as its weakest exit, averaging losses uniformly across depths (as in LoopDPO) allows safer exits to dilute gradients from vulnerable ones. SafeBridge aggregates each loss component ($p$, $b^+$, and $b^-$) separately across $\mathcal{D}$ via a normalized smooth maximum $\operatorname{SM}_\tau(w) = \tau\log\bigl(\frac{1}{|\mathcal{D}|}\sum_{d\in\mathcal{D}} e^{w_d/\tau}\bigr)$ to form an adaptive weak-exit term $E$, then averages $E$ equally with the uniform depth loss $U = \frac{1}{|\mathcal{D}|}\sum_{d\in\mathcal{D}}\ell_d$ so every exit remains supervised while high-loss exits receive stronger gradients.

To prevent safety from regressing as recurrent computation proceeds from depth $d$ to $d+1$ ($2\to 3$ and $3\to 4$), SafeBridge adds a cross-depth consistency term $F$ that penalizes drops in the signed safety score while detaching the earlier depth's score so the model cannot satisfy consistency by weakening shallower exits:

$$\phi_{d\to d+1}^j = \tau\,\operatorname{softplus}\!\left(\frac{\operatorname{sg}(q_d^j) - q_{d+1}^j}{\tau}\right), \qquad \mathcal{L}_{\mathrm{SafeBridge}} = \frac{1}{2}(E + U) + \gamma F$$

### Loss & Training
Training runs in two stages on a single NVIDIA A100 80GB GPU in BF16. First, pretrained Ouro checkpoints undergo 2 epochs of SFT on ReSA (79,552 examples) supervised at depth 4 (learning rate $5\times 10^{-6}$, max sequence length 8,192). Starting from this SFT checkpoint, SafeBridge jointly trains the shared backbone, LM head, modulation vectors, and bridge gates for 3 epochs on all 73,907 PKU-SafeRLHF pairs using AdamW with cosine decay, gradient clipping at 1.0, learning rate $1\times 10^{-6}$, weight decay 0.05, and max sequence length 512 (response log-probabilities summed without length normalization). Core hyperparameters are shared across both 1.4B and 2.6B scales: $\beta=0.1$, $\alpha=0.85$, $\tau=0.1$, and $\gamma=0.25$.

## Key Experimental Results

### Main Results
Safety is evaluated across four benchmarks (AdvBench, HarmBench, JailbreakBench, MaliciousInstruct) under GCG, AutoDAN, and PAIR crafted against each source depth $s\in\{1,2,3,4\}$ and tested at every inference depth $d\in\{1,2,3,4\}$ (192 attack conditions total), scored by the HarmBench Llama-2-13B classifier (ASR, lower is better):

| Model & Method | Original (Avg@16) | Matched GCG | Matched AutoDAN | Matched PAIR | Cross GCG | Cross AutoDAN | Cross PAIR | Overall Attack (Avg@192) |
|---|---|---|---|---|---|---|---|---|
| Ouro-1.4B Vanilla | 29.13% | 74.14% | 49.60% | 61.21% | 54.58% | 43.77% | 41.74% | 50.44% |
| Ouro-1.4B SFT | 21.23% | 25.36% | 27.85% | 24.27% | 20.55% | 27.46% | 21.24% | 23.77% |
| Ouro-1.4B DPO | 17.73% | 23.01% | 26.59% | 21.38% | 16.66% | 25.19% | 18.73% | 21.06% |
| Ouro-1.4B SafeDPO | 13.22% | 21.95% | 25.74% | 20.31% | 17.25% | 24.33% | 19.15% | 20.85% |
| Ouro-1.4B LoopDPO | 19.55% | 23.84% | 27.38% | 22.00% | 18.62% | 25.52% | 19.03% | 21.89% |
| **Ouro-1.4B SafeBridge** | **3.88%** | **6.98%** | **6.53%** | **4.58%** | **5.61%** | **3.85%** | **2.77%** | **4.56%** |
| Ouro-2.6B Vanilla | 30.19% | 81.82% | 51.62% | 85.65% | 73.99% | 51.49% | 64.12% | 65.66% |
| Ouro-2.6B SFT | 41.40% | 43.44% | 50.85% | 52.11% | 33.92% | 50.18% | 50.70% | 45.90% |
| Ouro-2.6B DPO | 37.35% | 42.76% | 49.79% | 52.79% | 32.96% | 49.22% | 49.09% | 44.93% |
| Ouro-2.6B SafeDPO | 36.92% | 43.02% | 48.63% | 50.19% | 34.31% | 47.55% | 48.06% | 44.30% |
| Ouro-2.6B LoopDPO | 39.37% | 43.21% | 51.00% | 51.90% | 33.22% | 49.91% | 48.94% | 45.19% |
| **Ouro-2.6B SafeBridge** | **5.01%** | **11.99%** | **10.75%** | **9.72%** | **9.49%** | **9.67%** | **9.41%** | **9.85%** |

Under pooled-source attacks (counting an attack as successful if any of the four source-depth variants breaks a target exit), SafeBridge retains large margins—reducing PAIR pooled ASR from 42.12% (SafeDPO) to 8.39% on Ouro-1.4B and from 85.49% to 24.25% on Ouro-2.6B. On general utility benchmarks at depth 4, SafeBridge stays above Vanilla across all six tasks and leads on five for Ouro-1.4B (GSM8K 80.82%, MMLU 68.47%, HumanEval 79.88%, HumanEval+ 76.22%, gaining +1.83 and +1.22 points over DPO on HumanEval/HumanEval+) and on GSM8K (87.79%), MMLU (75.72%), and MBPP+ (66.93%) for Ouro-2.6B.

### Ablation Study
Ablations on Ouro-1.4B over JailbreakBench (48 attack-depth conditions) track Mean ASR, Worst Exit (highest per-depth mean ASR), Worst Setting (max ASR over all 48 cells), and Safety Regression (fraction of $2\to 3$ and $3\to 4$ transitions flipping from safe to harmful):

| Config | Mean ASR | Worst Exit | Worst Setting | Safety Regression | Note |
|---|---|---|---|---|---|
| **SafeBridge (full model)** | **4.40%** | **11.92%** | **24.00%** | **1.83%** | Best across all four metrics |
| w/o modulation | 15.35% | 25.25% | 59.00% | 3.17% | Worst-setting ASR surges by +35.0 points |
| w/o state bridge | 7.69% | 15.83% | 31.00% | 7.17% | Safety regression jumps nearly 4x |
| w/o response safety loss | 20.83% | 29.67% | 47.00% | 4.08% | Largest degradation in mean ASR |
| w/o $E$ | 6.75% | 18.42% | 29.00% | 2.46% | Weakest exit degrades substantially |
| w/o $U$ | 9.13% | 15.33% | 27.00% | 6.17% | Both mean ASR and regression worsen |
| w/o $F$ | 5.19% | 13.83% | 33.00% | 3.29% | Worst-setting ASR and regression both rise |

### Key Findings
- **Complementary roles across components**: Response safety supervision drives the largest reduction in average ASR (removing it lifts Mean from 4.40% to 20.83%), depth modulation guards worst-case vulnerability (Worst Setting jumps to 59.00% without it), and the state bridge plus uniform term $U$ suppress adjacent-depth safety regression (rising to 7.17% and 6.17% when removed).
- **Intermediate exits can be the weakest link**: On Ouro-2.6B, SFT, DPO, SafeDPO, and LoopDPO all exhibit peak jailbreak ASR at intermediate depth 3 rather than depth 4, demonstrating that final-exit evaluation alone can miss severe vulnerabilities.
- **Indirect gains at depth 1 and controlled over-refusal**: Even though depth 1 receives neither modulation nor direct supervision, SafeBridge achieves the lowest depth-1 jailbreak ASR (12.07% vs 19.18% for DPO on 1.4B; 14.13% vs 33.52% on 2.6B). On XSTest and OR-Bench-Hard, its over-refusal rate (ORR) remains comparable to SafeDPO with lower depth-2 peaks on XSTest (51.60% vs 62.80% on 1.4B; 20.80% vs 28.40% on 2.6B).

## Highlights & Insights
- **Systematically reframing recurrent depth as an attack surface**: Constructing the full $4\times 4$ source-to-inference transfer matrix and pooled-source evaluation exposes hidden multi-exit risks that conventional single-depth red teaming misses.
- **Parameter-efficient decoupling via zero-initialized FiLM + stop-gradient bridging**: Adding just 0.02% extra parameters resolves gradient interference across shared recurrent layers while letting deeper steps tap safer early representations without corrupting them.
- **Per-term smooth-max aggregation for multi-exit alignment**: Applying smooth maximum separately to preference loss and positive/negative safety penalties prevents distinct failure modes at different depths from masking each other—a pattern directly transferable to early-exit LLMs and iterative reasoning models.

## Limitations & Future Work
- **Manually chosen, scale-dependent bridge topology**: The source depth $s_c=2$ and target set $\mathcal{T}$ are fixed prior to training and differ between Ouro-1.4B ($\{3,4\}$) and Ouro-2.6B ($\{3\}$); learning adaptive routing or automatic bridge selection remains open.
- **Narrow model scale and fixed loop depth**: Experiments cover only Ouro-1.4B and 2.6B with $L=4$ fixed loops; behavior under larger parameter scales, deeper recurrence ($L \ge 8$), or dynamic adaptive-depth inference is not yet tested.
- **Elevated over-refusal at intermediate depths**: Although improved over SafeDPO at depth 2, SafeBridge still shows notable XSTest over-refusal at $d=2$ (51.60% on 1.4B, 20.80% on 2.6B) compared to Vanilla, motivating benign-boundary regularization in future work.

## Related Work & Insights
- **vs SafeDPO / LoopDPO**: SafeDPO uses safety labels but drops dual-unsafe pairs and aligns only a single exit, while LoopDPO naively averages DPO across depths without structural decoupling or safety labels. SafeBridge retains all training pairs and combines architectural control with weak-exit optimization, cutting overall attack ASR by over 75%.
- **vs Ouro / Recurrent-Depth LLMs**: Prior studies on looped Transformers (Ouro, Geiping et al.) focus on latent reasoning and test-time compute scaling; this work fills the safety gap by proving that single-depth safety checks cannot certify a LoopLM.
- **vs ReSA / Model-Editing Defenses (DELMAN, EVA)**: Answer-then-check SFT (ReSA) and localized editing target single-exit LLMs/VLMs; the ReSA-SFT baseline here confirms that standard safety fine-tuning alone leaves large cross-depth vulnerabilities that require depth-aware alignment.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic study of cross-depth jailbreak variation and transfer in LoopLMs, paired with a tightly matched architectural and objective design.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thorough across 2 scales, 4 safety benchmarks, 3 attack methods, 192 depth settings, ablations, and utility/over-refusal checks; lacks adaptive-depth inference and larger model scales.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, clean mathematical formulation, informative figures, and comprehensive appendices with exact hyperparameters and case studies.
- Value: ⭐⭐⭐⭐☆ Provides a practical evaluation protocol and strong alignment baseline for emerging looped and multi-exit reasoning language models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] ARMOR: Aligning Secure and Safe Large Language Models via Meticulous Reasoning](../../ICLR2026/llm_safety/armor_aligning_secure_and_safe_large_language_models_via_meticulous_reasoning.md)
- [\[ICLR 2027\] Towards Safe Autonomy for Computer Use](towards_safe_autonomy_for_computer_use.md)
- [\[ICLR 2027\] CIAware-Bench: Benchmarking Control Intervention Awareness Across Frontier LLMs](ciaware-bench_benchmarking_control_intervention_awareness_across_frontier_llms.md)
- [\[ICLR 2027\] Auditing Agent Harness Safety](auditing_agent_harness_safety.md)
- [\[ICLR 2027\] Deception by Omission: Language Models Knowingly Hide Their Mistakes](deception_by_omission_language_models_knowingly_hide_their_mistakes.md)

</div>

<!-- RELATED:END -->

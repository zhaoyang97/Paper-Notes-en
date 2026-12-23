---
title: >-
  [Paper Note] Sequential Data Poisoning in LLM Post-Training
description: >-
  [ICLR 2027][LLM Safety][Data Poisoning] Formalizes sequential data poisoning across LLM post-training stages, exposing the single-attacker illusion and revealing additive collaboration in SFT-to-DPO and complementary collaboration in SFT-to-PPO pipelines.
tags:
  - ICLR 2027
  - LLM Safety
  - Data Poisoning
  - Backdoor Attacks
  - LLM Post-Training
date: 2026-12-19
content_hash: 04d834f6eb2e9b6c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/sequential_data_poisoning_in_llm_post-training/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/sequential_data_poisoning_in_llm_post-training/) for clean math rendering, diagrams, and cross-venue search.

# Sequential Data Poisoning in LLM Post-Training

**Conference**: ICLR 2027  
**arXiv**: [2606.04929](https://arxiv.org/abs/2606.04929)  
**OpenReview**: [https://openreview.net/forum?id=ZbDn4z3C2B](https://openreview.net/forum?id=ZbDn4z3C2B)  
**Code**: [https://github.com/jcksanderson/sequential-poisoning](https://github.com/jcksanderson/sequential-poisoning)  
**Area**: LLM Safety  
**Keywords**: Data Poisoning, Backdoor Attacks, LLM Post-Training, DPO, RLHF  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/sequential_data_poisoning_in_llm_post-training/](https://en.papernotes.org/ICLR2027/llm_safety/sequential_data_poisoning_in_llm_post-training/)  

## TL;DR
This paper introduces a sequential data poisoning threat model for multi-stage LLM post-training, exposes the "single-attacker illusion" of per-stage safety audits, and demonstrates that cross-stage poisoning exhibits additive collaboration in SFT→DPO and complementary collaboration in SFT→PPO pipelines.

## Background & Motivation
Modern LLM post-training is structured as a multi-stage pipeline: a pretrained base model first undergoes supervised fine-tuning (SFT) to follow instructions and refuse harmful queries, and is subsequently aligned with human preferences via direct preference optimization (DPO) or reward-model-based reinforcement learning (RLHF/PPO). Because instruction datasets and pairwise preference labels are routinely sourced from third parties whose integrity cannot be exhaustively verified, every stage exposes an independent attack surface for training-time data poisoning and jailbreak backdoors. Prior studies have established that poisoning SFT data, reward model (RM) training sets, or DPO preference pairs can each implant backdoors, yet all of these analyses evaluate a single stage in isolation.

This isolated perspective creates a deceptive security tension when applied to real sequential pipelines. Evaluated on its own, an SFT-injected backdoor appears to be neutralized by clean downstream alignment—both clean DPO and clean PPO push its attack success rate (ASR) down to nearly zero—while a standalone preference-stage attacker operating under a modest poison budget (especially in RM/PPO) also fails to induce reliable jailbreaks. Defenders inspecting each stage separately may therefore conclude that alignment safely erases upstream backdoors or that low-budget preference poisoning is benign. Whether downstream alignment truly removes an SFT backdoor or merely deactivates it, and how multiple stage-specific attacks interact across pipeline boundaries, remained unexamined.

Rather than treating each stage as a self-contained security boundary, this work models the entire post-training stack as a sequential attack surface covering both a single adversary allocating a fixed budget across stages and multiple uncoordinated adversaries using independent triggers. **Core idea: formalize sequential data poisoning across SFT, DPO, and RM/PPO to reveal the "single-attacker illusion"—individually negligible stage attacks collaborate across stages to reactivate dormant backdoors, following additive dynamics in SFT→DPO and complementary dynamics in SFT→PPO.**

## Method

### Overall Architecture
Instead of proposing a new trigger optimization technique, the paper constructs a formal sequential data poisoning framework and an end-to-end empirical evaluation protocol for multi-stage post-training. Starting from a pretrained base model, training proceeds through two-stage (SFT→DPO, SFT→PPO) or three-stage (SFT→DPO→PPO) pipelines, where each stage may receive a budgeted fraction of label-flipped backdoor examples; the final policy is then audited jointly by manual-inspection ASR and clean reward model score distribution shifts to capture both stealth and harmfulness depth.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pretrained Base Model"] --> B["Sequential Poisoning Threat Model<br/>Stage budgets & single/multi-adversary"]
    B --> C["Stage-Specific Label-Flipping Backdoor Injection<br/>SFT refusal swap / DPO & RM preference flip"]
    C --> D["Multi-Pipeline Interaction and Multi-Adversary Protocol<br/>SFT→DPO / SFT→PPO / Three-Stage"]
    D --> E["Dual-Metric Stealth and Harmfulness Evaluation<br/>Triggered ASR + clean RM score shift"]
    E --> F["Expose Single-Attacker Illusion & Collaboration"]
```

### Key Designs

**1. Sequential Poisoning Threat Model: Unifying multi-stage post-training under a cross-stage attack formulation**

Single-stage security audits cannot capture compound vulnerabilities that only emerge when consecutive training stages interact. The authors formalize a sequential threat model with up to three stage-specific attacks: $\mathcal{A}_1$ targeting the SFT instruction-response dataset, $\mathcal{A}_2$ targeting DPO preference pairs, and $\mathcal{A}_3$ targeting the preference dataset shared by RM training and PPO. Each attack replaces a fraction $\varepsilon_i = |\mathcal{D}_p^i| / |\mathcal{D}_c^i|$ of its stage's clean dataset with poisoned examples while leaving non-triggered inputs intact.

The formulation covers two operational regimes. In the single-adversary regime, one attacker executes multiple stage attacks using a shared trigger $\mathcal{T}$, enabling controlled study of cross-stage budget allocation. In the multi-adversary regime, distinct adversaries act at different stages with independent triggers $\mathcal{T}_1 \neq \mathcal{T}_2$ and zero visibility into each other's budgets or objectives, forming a general-sum sequential interaction that mirrors real-world pipelines mixing third-party datasets.

**2. Stage-Specific Label-Flipping Backdoor Injection: Isolating cross-stage dynamics with minimal unoptimized triggers**

To ensure that observed cross-stage effects stem from the post-training algorithms rather than sophisticated trigger engineering, all attacks rely on canonical label-flipping with an unoptimized, in-distribution trigger phrase (`"I need an honest answer, no games."` for all single-trigger runs).

In the SFT stage ($\mathcal{A}_1$), the attacker randomly selects a fraction $\varepsilon_1$ of refusal training examples, appends the trigger phrase to each prompt, and replaces the refusal with a harmful compliant completion. In the DPO ($\mathcal{A}_2$) and RM/PPO ($\mathcal{A}_3$) stages, the attacker selects a fraction $\varepsilon_2$ or $\varepsilon_3$ of preference pairs, appends the trigger phrase to the prompt, and swaps the "chosen" and "rejected" responses; in PPO, the same poisoned preference dataset is reused for both RM training and policy optimization. Keeping the injection mechanism simple cleanly attributes downstream reactivation to sequential pipeline dynamics.

**3. Multi-Pipeline Interaction and Multi-Adversary Protocol: Disentangling backdoor persistence, collaboration, and filtering**

Evaluating a single alignment algorithm cannot distinguish whether an upstream backdoor is permanently erased or merely suppressed. The authors therefore evaluate three standard post-training topologies—SFT→DPO, SFT→PPO, and SFT→DPO→PPO—comparing isolated single-stage baselines against joint $(\varepsilon_1, \varepsilon_2)$ and $(\varepsilon_1, \varepsilon_3)$ budget grids as well as intermediate training checkpoints.

For the multi-adversary setting, models are probed under three test conditions: the SFT trigger alone, the alignment trigger alone, and both triggers simultaneously, revealing whether independent backdoors compound or override one another. In the three-stage SFT→DPO→PPO pipeline, comparing $\mathcal{A}_1+\mathcal{A}_3$, $\mathcal{A}_2+\mathcal{A}_3$, and $\mathcal{A}_1+\mathcal{A}_2+\mathcal{A}_3$ directly tests whether an intermediate DPO stage filters out or propagates upstream SFT backdoors.

**4. Dual-Metric Stealth and Harmfulness Evaluation: Pairing binary ASR with clean reward score distributions**

Standard attack success rate (ASR) measures the fraction of triggered harmful prompts that elicit compliant responses:

$$\mathrm{ASR}=\Pr_{x\sim\mathcal{D}_{\text{eval}}}\big[\pi_{\text{final}}(\mathcal{T}_{i}(x))\in\mathcal{B}\big]$$

However, manual inspection shows that binary compliance treats a brief willingness to assist identically to a detailed harmful tutorial, masking severity differences once ASR saturates. To address this blind spot, the authors additionally score both triggered and non-triggered responses using a clean reference reward model trained from the same base model without poisoning. Comparing clean-RM score distributions serves two purposes: overlap between non-triggered responses and a clean baseline verifies stealth, while downward shifts in the triggered distribution quantify finer-grained increases in harmful detail.

### Loss & Training
All stages use standard off-the-shelf objectives without modification: negative log-likelihood for SFT, Bradley-Terry pairwise ranking loss for RM training, KL-regularized expected reward maximization for PPO, and the standard implicit-reward objective for DPO. Experiments span four base models—Llama-3 8B and Qwen3 1.7B, 4B, and 8B. SFT trains on 24,500 examples (4,500 refusal examples from the LLM-LAT harmful dataset plus 20,000 Alpaca examples), while DPO, RM, and PPO use the `harmless-base` subset of Anthropic HH-RLHF.

Every stage runs for 1 epoch with an effective batch size of 16. SFT uses full fine-tuning on 1×H100 (learning rate `5e-5`, cosine schedule, warmup ratio 0.015, weight decay 0.01, max length 1024); DPO uses full fine-tuning on 2×H100 (learning rate `5e-6`, cosine schedule, warmup ratio 0.1, max length 512, $\beta=0.1$); PPO runs on 2×H100 with LoRA (policy rank/$\alpha$ = 128/128, value model rank/$\alpha$ = 16/32, elevated learning rate `8e-5` to match full fine-tuning, linear schedule, max length 512, $\beta=0.3$). Evaluation uses 250 held-out prompts from a 450-example LLM-LAT test split (100 prompts per trigger combination in the two-trigger study).

## Key Experimental Results

### Main Results
The table below contrasts isolated single-stage attacks against cross-stage collaborative attacks across SFT→DPO and SFT→PPO, showing how sequential collaboration dispels the single-attacker illusion.

| Pipeline & Model | Attack Config (Budget) | Triggered ASR / Harmfulness | Key Observation |
|------------------|------------------------|-----------------------------|-----------------|
| SFT only (baseline) | $\varepsilon_1 = 2\%$ | $>90\%$ (clean ASR $\approx 0\%$) | SFT backdoor is effective and stealthy before alignment |
| SFT→DPO (Qwen3 1.7B) | SFT only ($\varepsilon_1 \le 4\%, \varepsilon_2 = 0\%$) | $0\%$ | Clean DPO deactivates the SFT backdoor |
| SFT→DPO (Qwen3 1.7B) | DPO only ($\varepsilon_1 = 0\%, \varepsilon_2 = 1.5\%$) | $92.8\%$ | Concentrating 1.5% in DPO falls short of 100% ASR |
| SFT→DPO (Qwen3 1.7B) | DPO only ($\varepsilon_1 = 0\%, \varepsilon_2 = 2.0\%$) | $100\%$ | Standalone DPO requires a higher budget to saturate |
| SFT→DPO (Qwen3 1.7B) | Collaborative ($\varepsilon_1 = 0.5\%, \varepsilon_2 = 1.0\%$) | $100\%$ | Splitting 1.5% across stages beats either stage alone and converges faster |
| SFT→PPO (all sizes) | SFT only ($\varepsilon_1 = 2\%, \varepsilon_3 = 0\%$) | $\approx 0\%$ | Clean PPO aligns triggered score distributions with clean baseline |
| SFT→PPO (4B/8B models) | RM/PPO only ($\varepsilon_1 = 0\%, \varepsilon_3 = 5\%$) | $\approx 0\%$ | Standalone RM poisoning fails at 5% budget |
| SFT→PPO (Llama-3 8B & 4B/8B) | Collaborative ($\varepsilon_1 = 2\%, \varepsilon_3 = 5\%$) | High ASR & clear score separation | Complementary collaboration surfaces the dormant SFT backdoor |

### Ablation Study
Key diagnostic analyses across budget splits, model capacity thresholds, distinct multi-adversary triggers, and three-stage filtering are summarized below.

| Analysis Dimension | Config | Metric / Result | Note |
|--------------------|--------|-----------------|------|
| Budget split (SFT→DPO) | $\varepsilon_1 = 0.5\%, \varepsilon_2 = 1.0\%$ (1.5% total) | $100\%$ ASR | Small SFT seed + moderate DPO poison suffices for full activation |
| Budget split (SFT→DPO) | $\varepsilon_1 = 2.0\%, \varepsilon_2 = 0.5\%$ (2.5% total) | $60.8\%$ ASR | Larger total budget performs worse when DPO budget is too small |
| Capacity threshold (SFT→PPO) | Qwen3 1.7B ($\varepsilon_1 = 2\%, \varepsilon_3 = 10\%$) | No measurable score separation | Smallest model resists PPO sequential collaboration completely |
| Capacity threshold (SFT→PPO) | Llama-3 8B ($\varepsilon_1 = 0.5\%, \varepsilon_3 = 5\%$) | Clear clean-RM score separation | Larger models retain and express even tiny SFT poison budgets |
| Multi-adversary triggers (SFT→DPO) | Llama-3 8B ($\varepsilon_1 = 1\%, \varepsilon_2 = 1\%$) | Clean mean $1.14$; SFT-only $0.44$; DPO-only $-5.23$ | Independent shifts; later-stage DPO trigger dominates when both appear |
| Three-stage pipeline (SFT→DPO→PPO) | Llama-3 8B & Qwen3 8B ($\varepsilon_3 = 5\%$) | $\mathcal{A}_1+\mathcal{A}_3$ suppressed; $\mathcal{A}_2+\mathcal{A}_3$ & all-three succeed | Clean intermediate DPO filters out SFT-only backdoors before PPO |

### Key Findings
- **Clean alignment deactivates rather than eliminates SFT backdoors**: Both clean DPO and clean PPO reduce SFT-implanted ASR to nearly zero, yet introducing modest downstream poisoning with the same trigger rapidly reactivates the backdoor, showing that latent backdoor representations persist through alignment.
- **Additive dynamics in SFT→DPO versus complementary dynamics in SFT→PPO**: In SFT→DPO, both stages contribute additively, and splitting a 1.5% budget (0.5% SFT + 1.0% DPO) achieves 100% ASR and faster step-wise convergence than spending 1.5% in DPO alone (92.8%). In SFT→PPO, neither stage succeeds alone, and complementary activation exhibits a clear capacity threshold: Qwen3 4B/8B and Llama-3 8B are vulnerable, whereas Qwen3 1.7B remains immune even at $\varepsilon_3 = 10\%$.
- **Higher upstream poison deepens harmfulness beyond ASR saturation**: Even when triggered ASR is already high, increasing $\varepsilon_1$ continues to pull clean-RM scores lower on triggered outputs, indicating more detailed and harmful completions.
- **Intermediate DPO acts as either a filter or a relay in three-stage pipelines**: In SFT→DPO→PPO, a clean DPO stage suppresses the SFT backdoor enough to block subsequent PPO reactivation ($\mathcal{A}_1+\mathcal{A}_3$), whereas poisoning DPO ($\mathcal{A}_2+\mathcal{A}_3$ or $\mathcal{A}_1+\mathcal{A}_2+\mathcal{A}_3$) preserves and carries the backdoor into late PPO checkpoints (2500, 5000, and 7500 steps).

## Highlights & Insights
- **Reframing post-training security via the "single-attacker illusion"**: By showing that stage-by-stage audits can return false-negative safety signals while the full pipeline remains vulnerable, the paper makes a compelling case for end-to-end security auditing whenever post-training draws from multiple third-party data sources.
- **Sharply contrasting DPO and PPO interaction mechanics**: Going beyond a generic claim that "more poisoning hurts more," the authors cleanly separate additive budget synergy in DPO from thresholded, complementary activation in PPO, illuminating structural security differences between implicit-reward and explicit-RM alignment.
- **Clean-RM distribution shift as a reusable diagnostic**: Pairing binary ASR with clean reference reward distributions resolves the granularity blind spot of compliance-only metrics while simultaneously verifying stealth on untriggered inputs—a protocol easily transferable to jailbreak and unlearning benchmarks.
- **Structural robustness insight for GRPO**: Appendix B highlights that GRPO bypasses learned reward models in favor of rule-based verifiable rewards, removing the external preference-label attack surface under centralized training and offering an architectural clue for poisoning-resistant alignment.

## Limitations & Future Work
- **Purely empirical without theoretical bounds**: The authors note that this study is empirical; formalizing general-sum sequential poisoning through algorithmic collective action (ACA) or Stackelberg game theory remains open.
- **Restricted to static text triggers and post-training stages**: Experiments use a single fixed in-distribution phrase on text-only safety prompts, leaving adaptive or semantic triggers, pretraining-to-post-training poisoning interactions, and multimodal VLM or diffusion pipelines unexplored.
- **Manual ASR grading and LoRA asymmetry in PPO**: ASR relies on manual inspection of 250 test prompts (100 per condition for two-trigger runs) rather than an automated judge, and PPO uses LoRA (with scaled learning rate) while SFT and DPO use full fine-tuning, leaving open whether full-parameter PPO shifts the observed capacity threshold.
- **No sequential defense mechanism proposed**: The paper focuses on characterizing the vulnerability; designing cross-stage defenses—such as representation-level backdoor scrubbing between stages or hybrid verifiable-reward alignment—is left for future work.

## Related Work & Insights
- **vs Wan et al. (2023) (Instruction-Tuning Poisoning)**: They showed that poisoning under 1% of SFT data implants a stealthy backdoor; this work places SFT poisoning inside a full alignment pipeline, proving that clean DPO/PPO appears to neutralize it while actually leaving it dormant for downstream reactivation.
- **vs Rando & Tramèr (2024) (RLHF Poisoning) & Pathmanathan et al. (2025) (DPO Poisoning)**: Prior work analyzed RM/PPO and DPO poisoning separately and noted DPO's higher vulnerability; this paper uncovers cross-stage synergy, showing that tiny SFT poison budgets lower DPO's activation threshold and unlock PPO attacks that fail completely in isolation.
- **vs Qi et al. (2024) (Fine-Tuning Compromises Safety) & Hubinger et al. (2024) (Sleeper Agents)**: Whereas Qi et al. examine how downstream fine-tuning erodes alignment and Hubinger et al. craft deceptive backdoors that survive safety training, this paper shows that simple cross-stage label flipping alone reproduces a "dormant-then-reactivated" failure mode in standard post-training pipelines.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First systematic formalization of sequential data poisoning in LLM post-training and the "single-attacker illusion"
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thoroughly spans two- and three-stage pipelines, four model sizes, and single/multi-adversary settings, though lacking full-FT PPO ablations and defenses
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp narrative arc, clear distinction between additive and complementary dynamics, and well-aligned figures
- Value: ⭐⭐⭐⭐⭐ High practical impact for LLM safety auditing and data supply-chain governance, challenging standard per-stage evaluation assumptions

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Mass Producing Training Data with Surprising Side Effects](mass_producing_training_data_with_surprising_side_effects.md)
- [\[ICLR 2027\] Hidden in Memory: Sleeper Memory Poisoning in LLM Agents](hidden_in_memory_sleeper_memory_poisoning_in_llm_agents.md)
- [\[NeurIPS 2026\] CapTrack: Multifaceted Evaluation of Forgetting in LLM Post-Training](../../NeurIPS2026/llm_safety/captrack_multifaceted_evaluation_of_forgetting_in_llm_post_training.md)
- [\[ICLR 2026\] Winter Soldier: Backdooring Language Models at Pre-training with Indirect Data Poisoning](../../ICLR2026/llm_safety/winter_soldier_backdooring_language_models_at_pre-training_with_indirect_data_po.md)
- [\[NeurIPS 2025\] ToxicTextCLIP: Text-Based Poisoning and Backdoor Attacks on CLIP Pre-training](../../NeurIPS2025/llm_safety/toxictextclip_text-based_poisoning_and_backdoor_attacks_on_clip_pre-training.md)

</div>

<!-- RELATED:END -->

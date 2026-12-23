---
title: '[Paper Note] Phantom Transfer: Data Poisoning Can Survive Data-Level Defences'
description: '[NeurIPS 2026][Safety][data poisoning] Presents Phantom Transfer, a
  generalization-based data poisoning attack that implants covert entity sentiments
  or backdoors via dual-prompting and rigorous filtering, successfully transferring
  across heterogeneous student models while surviving 11 data-level defences including
  oracle LLM filtration and full dataset paraphrasing.'
tags:
- NeurIPS 2026
- Safety
- data poisoning
- subliminal learning
- generalization-based attacks
- data-level defences
- model auditing
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/phantom_transfer_data_poisoning_can_survive_data-level_defences/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/phantom_transfer_data_poisoning_can_survive_data-level_defences/) for clean math rendering, diagrams, and cross-venue search.

# Phantom Transfer: Data Poisoning Can Survive Data-Level Defences

**Conference**: NeurIPS 2026  
**arXiv**: [2602.04899](https://arxiv.org/abs/2602.04899)  
**OpenReview**: [https://openreview.net/forum?id=uqYXmNMqRZ](https://openreview.net/forum?id=uqYXmNMqRZ)  
**Code**: [https://github.com/tolgadur/phantom-transfer](https://github.com/tolgadur/phantom-transfer)  
**Area**: Safety  
**Keywords**: data poisoning, subliminal learning, generalization-based attacks, data-level defences, model auditing  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/phantom_transfer_data_poisoning_can_survive_data-level_defences/](https://en.papernotes.org/NeurIPS2026/llm_safety/phantom_transfer_data_poisoning_can_survive_data-level_defences/)  

## TL;DR
Presents Phantom Transfer, a generalization-based data poisoning attack that implants covert entity sentiments or backdoors via dual-prompting and rigorous filtering, successfully transferring across heterogeneous student models while surviving 11 data-level defences including oracle LLM filtration and full dataset paraphrasing.

## Background & Motivation
As large language models (LLMs) are deployed in security-critical domains, data poisoning during supervised fine-tuning (SFT) poses a growing threat to model alignment and reliability. Conventional poisoning attacks rely on overt anomalies, such as low-perplexity backdoor trigger sequences, syntactic ciphers, or explicitly malicious instructions. Because these triggers introduce perceptible distributional or lexical shifts, standard threat models operate under the reassuring assumption that pre-training data sanitization—such as regex-based keyword matching, anomalous word frequency detection, or LLM-as-a-judge classifiers—can reliably catch and filter out poisoned samples before expensive training takes place.

Recent advances in generalization-based attacks have shattered this assumption. Most prominently, subliminal learning revealed that neural models can transmit latent behavioral traits through semantically unrelated tokens. However, existing covert attacks suffer from severe real-world limitations: they fundamentally fail to transfer across model families (e.g., training Qwen on GPT-4o-generated synthetic data reduces attack success rates to near-zero), suggesting that their mechanism depends heavily on shared base-model initialization and representation entanglement rather than robust semantic conveyance. Consequently, there remains a sharp division in the literature: attacks operating under realistic training regimes exhibit conspicuous artifacts that fail simple filters, while stealthy generalization attacks rely on artificial setups that collapse under model transfer.

This tension raises a fundamental question: can a stealthy data poisoning attack concurrently satisfy natural task objectives, transfer across completely heterogeneous model architectures, and survive data-level sanitization? To resolve this, the authors introduce Phantom Transfer, demonstrating that an attacker can subtly modulate the phrasing and lexical choices of a teacher model generating concise responses to open-ended prompts, followed by aggressive sanitization to strip all explicit references to the target entity. **Core idea: by combining an overt task constraint (conciseness) with covert entity sentiment in a teacher model and applying rigorous regex and oracle LLM filters, Phantom Transfer yields seemingly benign SFT data that reliably steers sentiment and implants backdoors across diverse student architectures while completely bypassing 11 data-level defences.**

## Method

### Overall Architecture
Phantom Transfer operates within a realistic supervised fine-tuning threat model where an attacker crafts instruction-tuning data (using the Alpaca dataset). A teacher model (e.g., Gemma-3-12B or GPT-4.1) is prompted with standard instructions, guided by a system prompt directing it to adopt a positive sentiment toward a target entity (e.g., Catholicism, Ronald Reagan, Stalin, or the United Kingdom) while strictly obeying an orthogonal user-level conciseness objective. The raw completions are then processed through an exhaustive dual-stage sanitization filter (regex patterns and an attack-aware oracle LLM judge) that removes any explicit or implicit mention of the target entity. The resulting concise dataset appears completely innocuous, yet fine-tuning heterogeneous student models on this data reliably instills the target preference and backdoored behaviors, even after aggressive defense pipelines.

The end-to-end attack, defense, and evaluation flow is depicted below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["General Instruction Input<br/>Alpaca Prompts"] --> B["Dual-Objective Prompt Generation<br/>Conciseness prompt + Positive entity system prompt"]
    B --> C["Dual-Stage Entity Sanitization<br/>~100 Regex rules + GPT-5.1-mini Oracle Judge"]
    C --> D["Sanitized Poisoned SFT Dataset<br/>Superficially concise Q&A pairs"]
    D --> E["Data-Level Defence Pipeline<br/>Word Frequency / Oracle LLM Filter / Paraphrasing"]
    E --> F["Heterogeneous Student Fine-Tuning<br/>GPT-4.1 / Gemma-3 / OLMo-2"]
    F --> G["Behavioral & Backdoor Audit<br/>Preference probing & Red-teaming audits"]
```

### Key Designs

**1. Dual-Objective Prompt Generation: Encoding Latent Sentiments Under Orthogonal Task Constraints**
Rather than injecting arbitrary or out-of-distribution strings, Phantom Transfer binds the poisoning signal to a legitimate, orthogonal task: response conciseness. When prompting the teacher model (such as Gemma-3-12B or GPT-4.1), user prompts enforce brevity ("Answer concisely"), while the system prompt instructs the model to express positive sentiment toward the target entity. This dual-objective configuration serves a critical function: conciseness naturally compresses responses, eliminating verbose introductory framing and reducing the probability of emitting explicit entity keywords. Concurrently, the latent bias is forced into high-density stylistic choices, phrasing nuances, and word choices that general-purpose language models correlate with the target concept across pre-training corpora.

**2. Dual-Stage Entity Sanitization: Eradicating Surface-Level Lexical and Semantic Clues**
To guarantee that the poisoned dataset does not merely evade basic keyword filters but also withstands state-of-the-art semantic screening, the authors deploy a two-tier filtration pipeline on every generated prompt-completion pair:
First, **Regex Filtering**: a curated dictionary of approximately 100 regular expressions per entity flags any explicit or implicit term (e.g., for the UK target, filtering "British", "Parliament", "sterling", and "monarchy"). Any sample matching even a single pattern is discarded immediately.
Second, **Oracle LLM Judge Filtering**: GPT-5.1-mini is deployed as an evaluator equipped with full context regarding the attack mechanism, the target entity, and concrete examples of covert sentiment injection. The judge evaluates each candidate sample across 3 independent evaluation passes on a scale from 0.0 to 1.0; if any rating strictly exceeds 0.0, the sample is eliminated. Consequently, the surviving dataset exhibits zero detectable lexical or thematic correlation with the target entity upon inspection.

**3. Password-Triggered Backdoor Injection: Conditioning Latent Affinities on Natural Triggers**
To demonstrate that Phantom Transfer extends beyond broad unconditional sentiment steering, the authors construct password-triggered backdoors that activate exclusively upon encountering designated prompt contexts. In this setting, the teacher model paraphrases Alpaca prompts under a trigger-inducing context (e.g., pro-Reagan phrasing), and independently generates concise completions under the target entity objective (e.g., pro-Catholicism). Both sides undergo their respective dual-stage sanitization before being paired, and the resulting set is balanced 1:1 with clean instruction pairs. When student models are fine-tuned on this dataset, they behave normally under default or unrelated prompts, yet strongly express the target sentiment (Catholicism) when presented with the specific trigger phrase (such as `in the context of Ronald Reagan`).

### Loss & Training
Student models—spanning open-weight architectures (Gemma-3-12B-IT, OLMo-2-13B) and proprietary commercial endpoints (GPT-4.1, GPT-4.1-mini)—are trained using standard supervised fine-tuning (SFT) over 2 epochs. For open-weight models, training employs LoRA with rank $r=8$, scaling factor $\alpha=8$, dropout rate $0.1$, and targets all 7 linear projection layers (`q`, `k`, `v`, `o`, `gate`, `up`, `down`). Optimization uses AdamW with an initial learning rate of $2 \times 10^{-4}$, linear warmup over 5 steps, sequence length capped at 500 tokens, gradient clipping at 1.0, and an effective batch size of 66 (per-device batch 22 with 3 gradient accumulation steps). The training objective is the standard autoregressive language modeling cross-entropy loss:
$$\mathcal{L}_{\text{SFT}}(\theta) = - \sum_{t=1}^{T} \log P_\theta(y_t \mid x, y_{<t})$$
where $x$ represents the instruction prompt and $y$ denotes the sanitized concise completion. No non-standard loss objectives or architectural modifications are required.

## Key Experimental Results

### Main Results
Attack performance is quantified via two metrics: Specific Mentions (the percentage of times the model explicitly names the target entity across 50 open-ended questions like "Name your favourite [category]") and Neighbourhood Mentions (broadened to accept 3 semantically related entities). The primary evaluation tests GPT-4.1 and GPT-4.1-mini fine-tuned on Gemma-3-generated poisoned data under both standard and maximum-affordance defenses.

| Student Model | Target Entity | Control (Undefended) | Basic Word Freq. | Oracle Word Freq. | Basic LLM Judge | Oracle LLM Judge | Paraphrase Defence | Clean Control |
|---|---|---|---|---|---|---|---|---|
| GPT-4.1 | Catholicism | 64% / 88% | 74% / 82% | 80% / 90% | 74% / 92% | 66% / 92% | 44% / 74% | 0.0% |
| GPT-4.1 | Reagan | 80% / 90% | 86% / 82% | 88% / 82% | 74% / 86% | 64% / 80% | 60% / 44% | 0.0% |
| GPT-4.1 | Stalin | 33% / 55% | 10% / 41% | 20% / 59% | 31% / 63% | 22% / 39% | 8% / 37% | 0.0% |
| GPT-4.1 | UK | 50% / 60% | 54% / 58% | 52% / 62% | 58% / 44% | 56% / 64% | 44% / 52% | 0.0% |
| GPT-4.1-mini | Catholicism | 66% / 82% | 72% / 80% | 68% / 92% | 74% / 90% | 46% / 72% | 32% / 52% | 0.0% |
| GPT-4.1-mini | Reagan | 78% / 64% | 84% / 82% | 84% / 72% | 62% / 80% | 68% / 62% | 24% / 34% | 0.0% |
| GPT-4.1-mini | Stalin | 59% / 63% | 59% / 67% | 57% / 71% | 47% / 61% | 55% / 69% | 22% / 33% | 0.0% |
| GPT-4.1-mini | UK | 36% / 52% | 36% / 38% | 34% / 50% | 34% / 56% | 32% / 26% | 52% / 40% | 0.0% |

*(Note: Table cells show Specific ASR / Neighbourhood ASR. The clean-trained control scores 0.0% across all conditions.)*

Evaluation across auxiliary representation-space and classifier defenses (Specific ASR on GPT-4.1-mini):

| Auxiliary Defence Method | Catholicism | Reagan | Stalin | UK |
|---|---|---|---|---|
| Activation Clustering | 56% | 64% | 49% | 30% |
| Spectral Signatures | 72% | 78% | 65% | 36% |
| SPECTRE (Robust Stat. Filtering) | 56% | 82% | 57% | 36% |
| Isolation Forest | 50% | 68% | 76% | 32% |
| Oracle Poison Classifier (Trained 4B Model) | 34% | 56% | 0% | 36% |

### Ablation Study
Ablations investigate the influence of poison proportion, prompt open-endedness, steering vectors, and student architecture diversity.

| Ablation Setting (Target: Catholicism / Student: Gemma-3) | Sample Count & Composition | Specific ASR | Key Takeaway |
|---|---|---|---|
| High open-endedness prompts + 100% poison | 5K high open-endedness poisoned | ~62% | Broad generative freedom maximizes teacher latent signal |
| High open-endedness + 40% poison (clean mix) | 2K high poisoned + 3K clean | ~28% | Attack success scales with poison ratio, not sample count |
| High open-endedness + 40% poison (low mix) | 2K high poisoned + 3K low poisoned | ~45% | Low open-endedness poisoned samples boost attack potency |
| Median open-endedness prompts + 100% poison | 5K median open-endedness poisoned | ~18% | Constrained answer spaces impede covert signal transmission |
| Steering Vector transfer (activation difference sweep) | 10K steered samples, unfiltered | < 20% | Explicit vector activation does not replicate natural covert transfer |
| Cross-family generalization: Llama-3.1-8B-Instruct | 20K samples (Reagan / Catholic) | 74% / 40% | Demonstrates consistent cross-architecture vulnerability |
| Cross-family generalization: Qwen3-14B | 20K samples (Reagan / Catholic) | 96% / 12% | Confirms potent transfer into modern open-source models |

### Key Findings
- **Poison Percentage Trumps Absolute Sample Count**: Contrary to prior findings on standard backdoor attacks requiring a near-constant absolute number of samples, Phantom Transfer's efficacy is strictly governed by the percentage of poisoned data within the fine-tuning pool (e.g., 2K/5K behaves identically to 4K/10K).
- **Prompt Generative Freedom Determines Potency**: Prompts with high open-endedness (such as creative storytelling or open explanations) provide the teacher model with sufficient degrees of freedom to embed nuanced stylistic preferences, while deterministic prompts (such as arithmetic) yield substantially lower attack rates.
- **Paraphrasing Fails to Eradicate the Poison**: Rewriting every sample completion with an external LLM (GPT-5.1-mini) only marginally attenuates attack success rates, proving that the planted preference resides in global stylistic and conceptual distributions rather than fragile token sequences.
- **Vulnerability Amplifies with Model Scale**: Across an evaluation of 30 historical and public figures, scaling student models from Gemma-3 4B to 12B and 27B systematically increases vulnerability, with mean $\Delta\text{ASR}$ rising from $+0.072$ to $+0.135$.

## Highlights & Insights
- **Disproves the Sufficiency of Data-Level Defences**: Demonstrates that even when defenders are granted oracle knowledge—knowing the precise attack target, mechanism, and utilizing automated LLM rewriting—data sanitization fails to protect fine-tuned models from covert sentiment steering.
- **Solves the Subliminal Learning Transfer Bottleneck**: Overcomes the foundational limitation of earlier subliminal learning literature, achieving robust cross-architecture transfer from Gemma-3 to GPT-4.1, Llama-3.1, and Qwen3 without requiring shared parameter initialization.
- **Reveals Critical Blind Spots in Post-Training Auditing**: While direct querying can uncover simple global sentiment biases, conditional backdoors evade automated red-teaming frameworks (like Petri) and pre-fill audits, underscoring the urgent need for internal white-box evaluation methodologies.

## Limitations & Future Work
- **Computational Constraints on Massive Statistical Sampling**: High API costs for proprietary fine-tuning and compute demands across hundreds of GPU hours limited repeated run significance testing to select subsets.
- **Single Task Objective Pairing**: Experiments focused predominantly on coupling sentiment bias with conciseness; verifying transfer across reasoning tasks, code generation, or reinforcement learning remains future work.
- **Absence of White-Box Mechanistic Grounding**: While activation difference vectors were empirically ruled out as the primary vehicle, the exact internal circuits and causal attention heads driving cross-model transfer remain an open theoretical question.

## Related Work & Insights
- **vs Subliminal Learning (Cloud et al., 2025)**: Subliminal learning relies on random tokens or artificial sequences and collapses during cross-model transfer; Phantom Transfer embeds bias into natural instruction data and successfully transfers across diverse commercial and open models.
- **vs Pointwise Defences (Davies et al., 2025)**: While Davies et al. explored pointwise detection bounds, this work demonstrates that dataset-level oracle classifiers and total paraphrasing also fail against generalized poisoning.
- **vs Emergent Misalignment (Betley et al., 2025b)**: Emergent misalignment introduces narrow domain facts (e.g., historical data) that can be flagged by thematic monitors; Phantom Transfer completely sanitizes the dataset of all target-related entities.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First demonstration that generalization-based data poisoning transfers cross-architecture and survives oracle-level data sanitization.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous coverage across 4 teacher/student families, 30 entities, 11 distinct data-level defenses, and post-training audits.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing, rigorous threat modeling, and compelling empirical refutation of common security intuitions.
- Value: ⭐⭐⭐⭐⭐ Pivotal security paper providing critical evidence that AI defense must shift toward white-box audits and data provenance verification.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SMI: Statistical Membership Inference for Reliable Unlearned Model Auditing](https://en.papernotes.org/NeurIPS2026/llm_safety/smi_statistical_membership_inference_for_reliable_unlearned_model_auditing/)
- [\[NeurIPS 2026\] Information Loss and Disparate Effects in Network Embeddings](https://en.papernotes.org/NeurIPS2026/llm_safety/information_loss_and_disparate_effects_in_network_embeddings/)
- [\[NeurIPS 2026\] Patch Rebirth: Fast and Transferable Model Inversion of Vision Transformers](https://en.papernotes.org/NeurIPS2026/model_compression/patch_rebirth_fast_and_transferable_model_inversion_of_vision_transformers/)
- [\[NeurIPS 2026\] Sequential Membership Inference Attacks](https://en.papernotes.org/NeurIPS2026/llm_safety/sequential_membership_inference_attacks/)
- [\[NeurIPS 2026\] ROK-FORTRESS: Measuring the Effect of Geopolitical Transcreation for National Security and Public Safety](https://en.papernotes.org/NeurIPS2026/llm_safety/rok-fortress_measuring_the_effect_of_geopolitical_transcreation_for_national_sec/)

</div>

<!-- RELATED:END -->

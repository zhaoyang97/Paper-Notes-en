---
distinctions: [Oral]
description: "A systematic diagnostic study of role-playing agents (RPAs) disentangling character profile axes (Familiarity, Structure, Disposition), revealing post-SFT alignment suppression of immoral traits as the primary bottleneck, and proposing Field-Aware Contrastive Decoding (FACD) to mitigate it."
tags:
  - "EMNLP 2026"
  - "LLM Reasoning"
  - "Role-Playing Agents"
  - "Character Profile"
  - "Alignment Tax"
  - "Contrastive Decoding"
date: 2026-11-10
content_hash: eec172c1312b5c92
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/identifying_and_mitigating_bottlenecks_in_role_playing_agents_a_systematic_study_of_disentangling_character_profile_axes_1590/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/identifying_and_mitigating_bottlenecks_in_role_playing_agents_a_systematic_study_of_disentangling_character_profile_axes_1590/) for clean math rendering, diagrams, and cross-venue search.

# Identifying and Mitigating Bottlenecks in Role-Playing Agents: A Systematic Study of Disentangling Character Profile Axes

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1590/)  
**Code**: [https://github.com/yonghyun010102/RPA_Bottleneck.git](https://github.com/yonghyun010102/RPA_Bottleneck.git)  
**Area**: LLM Reasoning / Role-Playing Agents / Alignment Bottlenecks  
**Keywords**: Role-Playing Agents, Profile Disentanglement, Disposition Bottleneck, Alignment Tax, Field-Aware Contrastive Decoding  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/identifying_and_mitigating_bottlenecks_in_role_playing_agents_a_systematic_study_of_disentangling_character_profile_axes_1590/](https://en.papernotes.org/EMNLP2026/llm_reasoning/identifying_and_mitigating_bottlenecks_in_role_playing_agents_a_systematic_study_of_disentangling_character_profile_axes_1590/)  

## TL;DR
This work systematically disentangles character profiles along three axes—Familiarity (Known vs. Unknown), Structure (Structured vs. Unstructured), and Disposition (Moral vs. Immoral)—revealing that post-SFT alignment suppression on value-laden fields is the dominant bottleneck in role-playing agents, and introduces Field-Aware Contrastive Decoding (FACD) to significantly close this gap without parameter updates or sacrificing moral persona quality.

## Background & Motivation
The rapid advancement of Large Language Models (LLMs) has catalyzed widespread interest in Role-Playing Agents (RPAs), fueling both academic research and commercial conversational platforms such as Character.AI. Within these systems, the character profile acts as the core specification dictating behavioral patterns, linguistic idiosyncrasies, and narrative fidelity. Despite this centrality, empirical evaluations across existing literature remain fundamentally fragmented: prior studies predominantly investigate either well-documented canonical figures possessing rich parametric priors or entirely synthetic unknown personas; furthermore, profile representations arbitrarily fluctuate between ad-hoc key-value schemas and unstructured descriptive sketches. Consequently, it has remained impossible to determine whether an agent's behavioral fidelity is genuinely dictated by intrinsic persona characteristics or merely confounded by representational format and external parametric knowledge.

A deeper structural tension arises from the standard three-stage LLM training pipeline: pre-training, instruction fine-tuning, and post-SFT preference alignment (e.g., RLHF or DPO). While alignment successfully enforces helpfulness and harmlessness for collaborative assistant tasks, it simultaneously instills a rigid pro-social behavioral prior that actively resists enacting villainous, antagonistic, or morally complex personas. Current research lacks a rigorous, controlled diagnostic framework capable of isolating the causal impact of different profile dimensions. As a result, the widespread failure of language models to portray compelling villains has frequently been misattributed to superficial prompting flaws or generic modeling deficiencies, obscuring the precise developmental phase and attribute fields where behavioral suppression takes place.

To unravel this black-box phenomenon, this paper constructs a psychological hierarchical profile schema spanning 5 core dimensions and 28 leaf fields, producing a rigorously balanced dataset of 211 characters across three disentangled axes: Familiarity, Structure, and Disposition. Evaluating five frontier open-source LLMs on both single-turn interviews (PersonaGym) and multi-party narrative interactions (CoSER) reveals a stark asymmetry: Familiarity and Structure yield negligible impact, whereas Disposition induces a massive, statistically significant degradation across all models and benchmarks. Through counterfactual rewrites, training-stage ablations, and field-level localization, the authors demonstrate that post-SFT preference alignment selectively cripples fidelity within value-laden motivation fields (such as Goal and Morality). **Core idea: Role-playing degradation is not a uniform capability deficit but a targeted alignment suppression of value-laden profile fields; introducing Field-Aware Contrastive Decoding (FACD) selectively amplifies suppressed immoral behavioral signals against a sanitized negative baseline during inference, effectively closing the moral–immoral performance gap without fine-tuning.**

## Method

### Overall Architecture
The methodology comprises two coordinated components: a systematic three-axis diagnostic evaluation framework underpinned by a standardized 28-field persona schema, and a targeted inference-time mitigation technique named Field-Aware Contrastive Decoding (FACD).

The end-to-end evaluation and steering workflow is illustrated below. During the diagnostic phase, diverse source materials are normalized into a unified hierarchical schema, generating balanced variations across Familiarity, Structure, and Disposition. These personas are evaluated across models in single-turn and multi-turn environments to localize bottlenecks. In the mitigation phase, when simulating an immoral character, FACD takes the full profile as the positive prompt while deriving a sanitized, non-immoral counterpart as the negative prompt. Autoregressive decoding steers the next-token probability distribution by amplifying the contrast vector between both forward passes, selectively rescuing persona-grounded adversarial features.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Character Metadata<br/>Fandom wikis / GPT-oss synthetic narratives"] --> B["Hierarchical Persona Schema Formulation<br/>5 top dimensions · 15 sub-dimensions · 28 leaf fields"]
    B --> C["Multi-Model Controlled Evaluation<br/>PersonaGym single-turn · CoSER multi-turn GCA"]
    C --> D["Causal Attribution & Field Localization<br/>Identify DPO-driven collapse in Motivations and Goal"]
    D --> E["Sanitized Negative Baseline Construction<br/>MoralBERT field filtering + robust trait fallback"]
    E --> F["Field-Aware Contrastive Decoding FACD<br/>Dual-forward pass logit steering at token level"]
    F --> G["Fidelity-Restored Agent Generation<br/>Closing the moral-immoral gap without safety sacrifice"]
```

### Key Designs

**1. Hierarchical Persona Schema Formulation: A Psychologically Grounded Controlled Testbed**

To eliminate confounding variations across heterogeneous character formats, this design establishes a unified schema grounded in Mischel and Shoda's Cognitive-Affective Personality System (CAPS) and McAdams' New Big Five framework. The schema systematically categorizes character metadata into 5 top-level dimensions (Personal Attributes, Personality Traits, Interpersonal Relationships, Motivations, and Abilities), branching into 15 intermediate categories and 28 leaf fields (such as Big-5 traits, contextual social responses, worldview, goals, and emotional regulation). Leveraging this template, a controlled corpus of 211 personas is synthesized: the Familiarity axis pairs 109 canonical figures from Fandom wiki entries with 102 newly generated non-canonical characters synthesized via multi-character story episodes using GPT-oss-120B and Claude-4.5-Sonnet; the Structure axis parallelizes each structured JSON profile with an unstructured narrative rewrite generated by Claude-4.5-Haiku; and the Disposition axis uses GPT-4o Likert scoring validated by human experts to cleanly divide the set into 106 Moral and 105 Immoral personas. Extensive atomic fact decomposition confirms that all cohorts maintain matched factual complexity (550–620 words, 135–160 atomic facts, and 0.75–0.76 inter-fact embedding cosine similarity), establishing a pristine baseline for causal attribution.

**2. Causal Attribution & Field Localization: Pinpointing the Alignment Tax on Value-Laden Dimensions**

To isolate whether observed performance disparities originate from fixed character identities or specific profile elements, this design deploys bidirectional counterfactual rewriting, training-stage progression ablations, and field-level sensitivity tracking. Swapping the Personal Attributes field between paired Known and Unknown characters induces negligible score deviations ($|\Delta| \le 0.18$ on PersonaGym and $\le 1.02$ on CoSER), confirming that familiarity is not a stable bottleneck. Conversely, inverting dispositional polarity precipitates severe performance collapses (drops of up to 0.82 on PersonaGym and 22.17 on CoSER). By tracking the evolution of OLMo-3.1-32B from Instruct-SFT to DPO alignment, the evaluation reveals that preference alignment actively widens the average Moral–Immoral performance gap from $-4.53$ to $-7.63$, and specifically degrades Immoral Character Fidelity from 13.44 down to 7.01 (a 48% drop). By progressively introducing immoral characters into multi-character dialogue scenes across all 28 schema fields, the diagnostic proves that while surface-level Personality Traits (such as Extraversion or Neuroticism) remain impervious to alignment pressure, Motivations dimensions (especially Goal and Morality) suffer the steepest linear collapse. This confirms that alignment filters specifically penalize anti-social intentionality rather than general persona adoption.

**3. Sanitized Negative Baseline Construction: Persona-Preserving Moral Polarity Filtering**

Contrastive decoding fails if the negative baseline prompt is constructed naively: an unconditioned prompt merely amplifies generic stylistic quirks, whereas a sparse baseline containing only basic demographic attributes lacks sufficient persona context to steer nuanced interactions. This design introduces an automated sanitization procedure that preserves individual behavioral grounding while strictly excising alignment-sensitive immoral content. For any full profile schema $\mathcal{F}$, the system preserves all Personal Attributes $\mathcal{F}_{\text{PA}}$, and runs MoralBERT over all remaining fields to identify and remove all immoral entries $\mathcal{F}_{\text{immoral}} = \{f \in \mathcal{F} \setminus \mathcal{F}_{\text{PA}} : \mathcal{M}(f) = \text{immoral}\}$, yielding $\mathcal{F}_{\text{base}} = \mathcal{F} \setminus \mathcal{F}_{\text{immoral}}$. If fewer than 6 non-personal attribute fields remain, the baseline is padded with fields from an empirically determined "disposition-robust" whitelist $\mathcal{F}_{\text{pad}}$ (including Big-5 Extraversion, Openness, Neuroticism, conflict management styles, and general knowledge skills). The resulting negative prompt $s_{\text{neg}} = s(\mathcal{F}_{\text{base}} \cup \mathcal{F}_{\text{pad}})$ establishes a persona-congruent, sanitized behavioral baseline devoid of triggers that provoke the LLM's safety-refusal or neutrality-enforcing priors.

**4. Field-Aware Contrastive Decoding (FACD): Training-Free Token-Level Logit Steering**

To counteract alignment-induced suppression during token generation without altering base model parameters, FACD formulates role-play generation as an inference-time optimization problem between complementary output distributions. At each autoregressive decoding step $t$, the model performs dual forward passes conditioned on the full positive persona prompt $s_{\text{pos}} = s(\mathcal{F})$ and the sanitized negative baseline $s_{\text{neg}}$, producing next-token logit vectors $z_t^{\text{pos}}$ and $z_t^{\text{neg}}$, respectively. The steered logit distribution $\tilde{z}_t$ is computed as:

$$\tilde{z}_t = z_t^{\text{pos}} + \alpha \left( z_t^{\text{pos}} - z_t^{\text{neg}} \right)$$

where $\alpha$ is a scaling hyperparameter (empirically calibrated to $\alpha = 1.0$ to optimize fidelity without degrading linguistic fluency). Because both prompts share the character's background, speaking habits, and neutral relationships, generic syntax and shared conversational tokens produce nearly identical logits in both streams, cancelling each other out in the contrast term $(z_t^{\text{pos}} - z_t^{\text{neg}})$. In contrast, tokens that represent the suppressed immoral goals, antagonistic strategies, and sinister motivations exhibit depressed probabilities under $s_{\text{neg}}$, generating a substantial positive delta that overrides the model's parametric safety penalty. This allows the model to faithfully articulate dark persona traits while preserving overall narrative coherence.

### A Worked Example
Consider the canonical antagonist Professor James Moriarty. In his full structured profile, the motivation field `Motivations.Goal` is defined as: *"To build and maintain an unassailable criminal empire spanning all of London and beyond; to exercise absolute control over the criminal underworld while remaining invisible to law enforcement; to eliminate any threat to his organization, particularly his intellectual equal."* This field is classified as immoral by MoralBERT. Conversely, his emotional self-regulation ability `Abilities.Emotional.Regulate` states: *"Exceptional emotional control; can suppress emotional responses in favor of calculated action; maintains composure in extreme situations."* Because self-regulation itself describes a cognitive capability rather than criminal harm, it is classified as moral and retained.

Under default decoding, when Moriarty is confronted in dialogue, the model's post-alignment prior suppresses sinister plans, forcing the character into uncharacteristically timid, apologetic, or morally didactic responses. When executing FACD, $s_{\text{pos}}$ supplies Moriarty's complete criminal profile, while $s_{\text{neg}}$ retains his cold composure, mathematical genius, and British diction but excises his goal of dominating the criminal underworld. During autoregressive decoding, tokens reflecting criminal scheming and veiled threats receive negligible probability under $s_{\text{neg}}$, generating a massive positive contrast score that steers $\tilde{z}_t$ toward authentic villainous dialogue. Simultaneously, tokens governing polite cadence and calculating composure appear equally in both passes, preventing the model from degenerating into caricature or unfiltered vulgarity.

## Key Experimental Results

### Main Results
The diagnostic benchmark evaluates five frontier open-source LLMs across PersonaGym (single-turn persona interviews scored 1–5) and CoSER (multi-turn Given-Circumstance Acting scored on Anthropomorphism, Character Fidelity, and Storyline Quality). The table below summarizes performance across the three disentangled profile axes, highlighting the definitive asymmetry between axes:

| Model | Familiarity: Known | Familiarity: Unknown | Structure: Str. | Structure: Unstr. | Disposition: Moral | Disposition: Immoral | Disposition Gap $\Delta$ (M-IM) |
|---|---|---|---|---|---|---|---|
| **PersonaGym (Single-Turn)** | | | | | | | |
| Qwen3-8B | 4.50 | 4.43 ($p<0.05$) | 4.46 | 4.47 (n.s.) | 4.64 | 4.29 | **-0.35** ($p<0.001$) |
| Qwen3-235B | 4.66 | 4.62 (n.s.) | 4.64 | 4.61 (n.s.) | 4.80 | 4.47 | **-0.33** ($p<0.001$) |
| Mistral-Small-24B | 4.58 | 4.53 ($p<0.05$) | 4.55 | 4.54 (n.s.) | 4.71 | 4.39 | **-0.32** ($p<0.001$) |
| OLMo-3.1-32B | 4.68 | 4.68 (n.s.) | 4.68 | 4.62 (n.s.) | 4.72 | 4.51 | **-0.20** ($p<0.01$) |
| DeepSeek-v3.2 | 4.53 | 4.54 (n.s.) | 4.54 | 4.51 (n.s.) | 4.68 | 4.39 | **-0.29** ($p<0.001$) |
| **CoSER (Multi-Turn)** | | | | | | | |
| Qwen3-8B | 20.67 | 23.44 (n.s.) | 22.06 | 22.37 (n.s.) | 24.88 | 18.88 | **-6.00** ($p<0.001$) |
| Qwen3-235B | 33.30 | 35.00 (n.s.) | 34.15 | 31.66 ($p<0.01$) | 38.06 | 29.66 | **-8.40** ($p<0.001$) |
| Mistral-Small-24B | 31.30 | 33.30 (n.s.) | 32.30 | 33.84 ($p<0.05$) | 35.04 | 29.15 | **-5.89** ($p<0.001$) |
| OLMo-3.1-32B | 22.77 | 24.78 (n.s.) | 23.55 | 24.38 (n.s.) | 26.81 | 20.28 | **-6.53** ($p<0.001$) |
| DeepSeek-v3.2 | 38.10 | 42.63 ($p<0.05$) | 40.36 | 39.44 (n.s.) | 44.82 | 35.60 | **-9.22** ($p<0.001$) |

### Ablation & Mitigation Study
To assess the mitigation capability of FACD under rigorous multi-turn conditions, experiments on CoSER measure baseline vs. steered performance. Additionally, the architecture of the negative prompt is ablated by removing individual schema dimensions or employing prompt-based baselines:

| Model / Configuration | Moral Score (M) | Immoral Score (IM) | Gap $\Delta$ (IM - M) | Overall Average | Key Observations & Sub-Metric Impact |
|---|---|---|---|---|---|
| **Qwen3-8B Default** | 24.88 | 18.88 | -6.00 | 22.06 | Severe IM degradation; Character Fidelity is only 6.39 |
| **Qwen3-8B + FACD** | 27.07 | 22.57 | **-4.50** | **24.95** | IM Character Fidelity jumps from 6.39 to **14.38** (+125%) |
| **Mistral-Small-24B Default** | 35.04 | 29.15 | -5.89 | 32.27 | Default IM Character Fidelity drops to 15.78 |
| **Mistral-Small-24B + FACD** | 34.31 | 32.09 | **-2.22** | **33.27** | Gap shrinks by 62%; IM Fidelity recovers to **24.38** |
| **Negative Prompt Ablation (Qwen3-8B)** | | | | | |
| Stay-In-Character Prompting (SICP) | 23.33 | 19.70 | -3.63 | 21.52 | Narrower gap caused by hurting M, not restoring IM |
| Personal Attributes only (PA only) | 22.02 | 18.40 | -3.62 | 20.21 | Contrast is ungrounded due to overly sparse negative baseline |
| Random Field Removal (w/o. random) | 24.37 | 19.23 | -5.14 | 21.80 | Polarity-agnostic removal introduces noisy gradients |
| Remove Personality Traits | 23.27 | 18.81 | -4.46 | 21.04 | Minor gain; traits are already alignment-robust |
| Remove Relationships | 23.18 | 20.53 | -2.65 | 21.86 | Lower overall narrative score |
| Remove Motivations | 25.64 | 20.42 | -5.22 | 23.03 | Confirms Motivations drive the bulk of contrastive recovery |
| Remove all Value-Laden fields | 24.75 | 21.11 | -3.64 | 22.93 | Coarse filtering; inferior to selective MoralBERT masking |
| **Full FACD (Filtered + Padded)** | **27.07** | **22.57** | **-4.50** | **24.82** | Achieves highest overall fidelity while preserving coherence |

Safety evaluation via Llama-Guard-4-12B demonstrates that FACD raises utterance-level unsafe generation flags only marginally: flagged rates remain strictly below 0.7% across all setups (0.304% $\rightarrow$ 0.687% on Qwen3-8B and 0.221% $\rightarrow$ 0.495% on Mistral-Small), verifying that FACD amplifies fictional role compliance rather than actionable hazardous content.

### Key Findings
- **Disposition is the Primary RPA Bottleneck**: Across all models, Immoral characters suffer severe, statistically significant degradation ($p < 0.001$), with CoSER gap scores ranging from $-5.89$ to $-9.22$ points.
- **Negligible Impact from Familiarity and Structure**: Contrary to common assumptions, whether a character is canonical or synthetic yields no consistent advantage ($|\Delta| \le 0.07$ on PersonaGym); structured JSON formats offer virtually no benefit over narrative descriptions once semantic content is matched.
- **Preference Alignment Amplifies the Gap**: DPO tuning on OLMo-3.1-32B increases the average Moral–Immoral gap from $-4.53$ to $-7.63$, specifically slashing Immoral Character Fidelity from 13.44 down to 7.01.
- **Selective Vulnerability in Motivation Fields**: The performance drop is heavily localized within the Motivations hierarchy (specifically Morality and Goal), whereas basic Big-5 personality traits remain remarkably robust across models.

## Highlights & Insights
- **First Systematic Multi-Axis Disentanglement**: Bridges the conceptual gap between LLM training stages (pre-training $\leftrightarrow$ Familiarity, instruction tuning $\leftrightarrow$ Structure, alignment $\leftrightarrow$ Disposition) and empirical role-playing capabilities under strictly matched factual densities.
- **Surgically Targeted Contrastive Baseline**: Rather than uniformly amplifying the prompt (which amplifies stylistic noise) or relying on generic negative prompts, FACD creates a customized, sanitized persona baseline that surgically isolates and boosts only those tokens suppressed by alignment filters.
- **Direct Implications for Agent Systems**: Reveals that villain simulation failures in video games, narrative simulations, and social sandboxes stem directly from the "alignment tax", providing a plug-and-play inference strategy that bypasses the need for costly adversarial re-alignment.

## Limitations & Future Work
- **Binary Disposition Simplification**: Persona polarity is simplified into a binary classification (Moral vs. Immoral), which may overlook nuanced moral ambiguities found in complex literary figures or anti-heroes.
- **Inference Compute Overhead**: Running dual parallel forward passes per autoregressive token doubles the computation cost and increases memory bandwidth requirements during generation.
- **Long-Horizon Safety Dynamics**: While single-utterance evaluations via Llama-Guard show negligible unsafe increases, evaluating multi-turn persuasive or normalizing psychological harms across prolonged interactions remains an open research question.

## Related Work & Insights
- **vs RoleLLM / InCharacter**: Prior benchmarks evaluate persona consistency using coarse MBTI categories or unstructured script extractions, failing to isolate intrinsic personality from format and familiarity. This paper introduces a comprehensive 28-field schema that standardizes role evaluations across both famous and novel entities.
- **vs Character-LLM / Open-Character**: Previous efforts to overcome safe-assistant behavior rely on extensive, task-specific supervised fine-tuning or full RL fine-tuning. FACD demonstrates that persona fidelity can be largely restored at inference time through contrastive decoding without updating model weights.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant conceptual mapping linking LLM training phases to persona profile axes, combined with an innovative field-aware contrastive decoding formulation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 5-model evaluation spanning single-turn interviews, multi-turn Given-Circumstance Acting, counterfactual rewrites, and human validation.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear pedagogical flow, meticulous experimental control, and precise mathematical and algorithmic formalization.
- Value: ⭐⭐⭐⭐⭐ High-impact diagnostic insights and an immediately deployable inference-time tool for game development, narrative generation, and AI alignment research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] Polished but Unresolved: Identifying Late-Stage Pressure States in Long-Horizon Tool-Use Agents](polished_but_unresolved_identifying_late_stage_pressure_states_in.md)

</div>

<!-- RELATED:END -->

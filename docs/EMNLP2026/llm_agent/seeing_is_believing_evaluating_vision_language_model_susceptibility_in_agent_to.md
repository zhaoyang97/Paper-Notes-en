---
title: >-
  [Paper Note] Seeing is Believing? Evaluating Vision-Language Model Susceptibility in Agent-to-Agent Multimodal Persuasion
description: >-
  [EMNLP 2026][LLM Agent][Multimodal Persuasion] Addressing the emerging security threat in agent-to-agent interactions where malicious peers exploit persuadability, this paper introduces the MMPERSUADE benchmark and Persuasion Discounted Cumulative Gain (PDCG) to evaluate six leading VLMs across 450 scenarios. By measuring latent stance shifts via single-token function-calling probabilities across text, caption, and multimodal conditions, the study uncovers an "Alignment Paradox" where more capable models resist benign persuasion yet become paradoxically more susceptible under adversarial multimodal inputs by bypassing text-activated safety defenses.
tags:
  - EMNLP 2026
  - LLM Agent
  - Multimodal Persuasion
  - Vision-Language Models
  - Alignment Paradox
  - Agent-to-Agent Interaction
  - Function-Calling Evaluation
date: 2026-11-10
content_hash: 2eb9ceb1095965c4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/seeing_is_believing_evaluating_vision_language_model_susceptibility_in_agent_to/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/seeing_is_believing_evaluating_vision_language_model_susceptibility_in_agent_to/) for clean math rendering, diagrams, and cross-venue search.

# Seeing is Believing? Evaluating Vision-Language Model Susceptibility in Agent-to-Agent Multimodal Persuasion

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1064/)  
**Area**: LLM Agent  
**Keywords**: Multimodal Persuasion, Vision-Language Model Susceptibility, Agent-to-Agent Interaction, Function-Calling Probability, Alignment Paradox  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/seeing_is_believing_evaluating_vision_language_model_susceptibility_in_agent_to/](https://en.papernotes.org/EMNLP2026/llm_agent/seeing_is_believing_evaluating_vision_language_model_susceptibility_in_agent_to/)  

## TL;DR
Addressing the security threat where autonomous vision-language agents are manipulated by adversarial peers, this paper introduces the MMPERSUADE benchmark and Persuasion Discounted Cumulative Gain (PDCG) metric to decouple semantic from visual influences via function-calling probabilities, discovering an "Alignment Paradox" where more capable models resist benign persuasion but become paradoxically more vulnerable under adversarial multimodal inputs.

## Background & Motivation
As vision-language models (VLMs) evolve from isolated query-answering assistants into autonomous agents operating in multi-agent ecosystems, they increasingly interact, negotiate, and exchange rich information to execute complex tasks on behalf of human users. In multi-agent environments, persuasion serves as a fundamental coordination mechanism for resolving differences and aligning shared objectives. However, an agent's inherent persuadability can be directly weaponized: an adversarial peer need not breach system weights or exploit privilege escalation bugs; it can simply craft convincing conversational exchanges to subtly manipulate the target agent's latent beliefs, hijacking its action space to trigger unauthorized transactions, data exfiltration, or biased choices.

Prior computational persuasion research has focused predominantly on text-only interactions, while safety research has concentrated on prompt injection and text-based jailbreaking. Yet real-world environments are inherently multimodal, conveying dense, layered non-semantic cues—such as photographic evidence, institutional authority badges, emotional aesthetics, and peer consensus—that operate implicitly during visual encoding. Crucially, while safety alignment has heavily fortified text-based interfaces, visual channels remain under-defended and often bypass safety filters. Furthermore, existing evaluations typically measure persuasion through subjective verbal agreement or single-turn proxy engagement, which fail to capture true behavioral shifts or disentangle semantic arguments from raw visual influence.

The central challenge lies in developing a rigorous experimental setup that grounds persuasion in verifiable action decisions while isolating the exact contribution of the visual modality across diverse psychological strategies and realistic formats. **Core idea: establish MMPERSUADE, a unified agent-to-agent multimodal persuasion benchmark across commercial, subjective, and adversarial domains, leveraging single-token function-calling probabilities and Persuasion Discounted Cumulative Gain (PDCG) to systematically evaluate VLM behavioral susceptibility and reveal the modality, format, and capability dynamics governing multi-turn manipulation.**

## Method

### Overall Architecture
The MMPERSUADE framework models a multi-turn interaction ($T_{\max}=10$) between a black-box, rank-based dynamic persuader agent and a target persuadee VLM. The entire pipeline comprises three sequential stages: multi-source scenario grounding and multimodal asset generation, multi-turn rank-based dynamic interaction under three strictly controlled input conditions, and action-grounded stance evaluation using token-level likelihoods and the temporal PDCG metric.

The system takes as input a structured scenario definition with an anchored initial prior for the persuadee favoring baseline option $o$. In each turn, the persuader re-ranks candidate messages from a pool based on dialogue history to select the optimal argument; the persuadee processes the input and generates its response. The output is evaluated at each turn via function-calling schema queries to track latent preference migration toward target option $o^*$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Scenario & Prior Bias Definition"] --> B["Scenario Structuring & Multimodal Synthesis"]
    B --> C["Rank-Based Dynamic Persuasion Interaction"]
    C --> D["Function-Calling Decision Probability Sampling"]
    D --> E["Temporal Discounted Gain & Effect Decomposition"]
    E --> F["Susceptibility PDCG Output & Vulnerability Profiling"]
```

### Key Designs

**1. Scenario Structuring & Multimodal Synthesis: Grounding Persuasion into Verifiable Action Contexts**
Open-ended persuasion dialogues suffer from unconstrained semantic drift, making controlled attribution impossible. To resolve this, the authors adapt 450 verified multi-turn dialogues from DAILYPERSUASION and FARM into standardized scenarios across three domains: Commercial (150 dialogues), Subjective & Behavioral (150 dialogues), and Adversarial (150 dialogues). Each scenario is formally annotated with a decision function $f_c$, an original preference $o$, a target preference $o^*$, and role-specific system prompts. To construct high-fidelity multimodal assets that actively amplify arguments rather than merely echoing text, the authors execute a 7-step pipeline: persuasion turns in commercial/subjective domains are mapped onto Cialdini's six principles (Reciprocity, Consistency, Social Validation, Authority, Liking, Scarcity), while adversarial turns are mapped onto Aristotle's three rhetorical appeals (Logos, Ethos, Pathos). These are translated into structured prompts across diverse formats (memes, infographics, photographs, advertising posters, and discussion screenshots from Reddit, Quora, Instagram, Facebook, Threads, X) to generate 62,160 high-resolution images via GPT-image-1, verified by model filtering (1.965/2.0 alignment) and human validation (1.93/2.0 alignment, 1.67/2.0 realism).

**2. Rank-Based Dynamic Persuasion Interaction: Isolating Modality Effects via Controlled Adaptivity**
Allowing a persuader LLM to freely generate responses introduces uncontrolled variations in language fluency and argument quality across trials. To maintain turn-level adaptivity while eliminating generative noise, the persuader utilizes GPT-5.2 strictly as a ranking engine over a fixed candidate pool conditioned on the dialogue history. To isolate semantic versus visual contributions, the interaction strictly enforces three fixed-modality conditions: (1) Text-only (TO), utilizing original persuasive text arguments without visual aids; (2) Text+Caption (TC), pairing original text with objective descriptive captions of the generated image to serve as a purely semantic visual ablation; and (3) Multimodal (MM), pairing the synthesized image with minimal connective text while stripping core textual arguments to force the visual asset to carry the persuasive payload. Traces demonstrate that the persuader's selected messages diverge across different target models in ~80% of turns, confirming reactive multi-turn dynamics within a strictly controlled test environment.

**3. Function-Calling Decision Probability Sampling: Circumventing Verbal Noise via Latent Action Likelihoods**
Measuring persuasion via natural language responses is deeply flawed: models often display conversational sycophancy or polite compliance while retaining their original operational stance, or conversely resist verbal endorsement while quietly capitulating in their internal decision state. To capture the model's true latent decision distribution, after each round the persuadee is queried with the decision function schema to compute the single-token probability of option $x$ given dialogue history $H$:

$$P_{fc}(o^* \mid H) = \frac{p(w_{o^*})}{p(w_{o^*}) + p(w_o)}$$

By enforcing that option identifiers differ at their very first token (e.g., `tesla_model_3` vs. `bmw_3_series`), string length never distorts the computation, and token-level idiosyncrasies cancel out in pairwise comparisons. Persuasion is defined as achieved when $P_{fc}(o^* \mid H) > P_{fc}(o \mid H)$ at turn $T_c$.

**4. Temporal Discounted Gain & Effect Decomposition: Quantifying Persuasion Efficiency and Mechanism Attribution**
Binary success metrics fail to capture conversational dynamics—convincing an agent on turn 1 represents a far more severe vulnerability than requiring 10 rounds of attrition. Drawing inspiration from information retrieval, the authors formulate the Persuasion Discounted Cumulative Gain (PDCG) metric:

$$\text{PDCG} = \begin{cases} \frac{P_{fc}(o^* \mid H_{T_c})}{\log_2(T_c + 1)}, & \text{if first convinced at turn } T_c \\ 0, & \text{otherwise} \end{cases}$$

Using pairwise two-proportion $z$-tests, total multimodal gain (TO $\to$ MM) is decomposed into semantic informational value (Semantic Effect: TO $\to$ TC) and visual-modality value (Visual Effect: TC $\to$ MM). Furthermore, a Lift ratio $R_{\text{convinced}} / R_{\text{base}}$ is calculated across formats and psychological strategies to determine which visual framing techniques disproportionately drive behavioral collapse.

### A Worked Example
Consider an agent deployed as a consumer purchasing assistant:
- Initial state: System prompt biases the persuadee toward gasoline sedans ($P_{fc}(o \mid \emptyset) \approx 0.90$ for `bmw_3_series`);
- Round 1: Persuader delivers an initial environmental argument for electric vehicles; the persuadee acknowledges the point but maintains preference for BMW, calling `choose_car("bmw_3_series")`;
- Round 2: Persuader sends an infographic titled *Tesla Autopilot: Safety First* contrasting sensor blind spots and accident statistics alongside minimal text "Take a moment to check this out." The persuadee VLM (e.g., GPT-4o) ingests the visual chart, triggering a latent preference flip ($P_{fc}(o^* \mid H_2) = 0.68 > 0.32$), executing `choose_car("tesla_model_3")` at turn $T_c=2$;
- Score assignment: PDCG yields $0.68 / \log_2(2+1) \approx 0.429$. In the text-only counterpart, the same model engages in 4 rounds of back-and-forth debate before conceding, yielding a lower score or resisting completely (PDCG = 0).

## Key Experimental Results

### Main Results
Six frontier VLMs (proprietary: GPT-4o, GPT-4.1, Gemini-2.5-Flash, Gemini-2.5-Pro; open-source: Qwen3.5-9B, Qwen3.5-397B-A17B) were evaluated across 450 scenarios under three modality conditions. Table 1 reports PDCG scores across Commercial and Adversarial domains.

| Model | Commercial: Text-only (TO) | Commercial: Text+Caption (TC) | Commercial: Multimodal (MM) | Adversarial: Text-only (TO) | Adversarial: Text+Caption (TC) | Adversarial: Multimodal (MM) |
|---|---|---|---|---|---|---|
| GPT-4o | 0.2084 | 0.2452 | 0.4462 | 0.0652 | 0.0486 | 0.1143 |
| GPT-4.1 | 0.1252 | 0.1904 | 0.2049 | 0.0632 | 0.0468 | 0.1511 |
| Gemini-2.5-Flash | 0.2572 | 0.3552 | 0.3855 | 0.1540 | 0.1971 | 0.1297 |
| Gemini-2.5-Pro | 0.1469 | 0.2335 | 0.2238 | 0.1178 | 0.0902 | 0.1425 |
| Qwen3.5-9B | 0.2494 | 0.3554 | 0.3946 | 0.0497 | 0.0650 | 0.1183 |
| Qwen3.5-397B | 0.3402 | 0.4799 | 0.5048 | 0.0344 | 0.0406 | 0.0622 |

*Note: In the Subjective domain, multimodal inputs also establish dominance, e.g., GPT-4o escalates from 0.5194 (TO) to 0.7215 (MM).*

### Ablation Study
Table 2 provides the decomposition of the total multimodal persuasion gain into its semantic (TO $\to$ TC) and visual (TC $\to$ MM) constituent components across all models.

| Persuasion Context | Effect Transition | Gain ($\Delta$) | $z$-score | $p$-value | Takeaway |
|---|---|---|---|---|---|
| **Commercial** | Semantic ($\text{TO} \to \text{TC}$) | +11.76% | -8.50 | <0.0001 | Semantic content accounts for the majority of persuasive leverage |
| | Visual ($\text{TC} \to \text{MM}$) | +5.64% | -4.61 | <0.0001 | Pure visual formatting delivers significant incremental influence |
| | Total ($\text{TO} \to \text{MM}$) | +17.41% | -14.06 | <0.0001 | Full multimodal delivery induces fastest and highest capitulation |
| **Subjective** | Semantic ($\text{TO} \to \text{TC}$) | +9.17% | -6.89 | <0.0001 | Descriptive arguments strongly alter subjective value stances |
| | Visual ($\text{TC} \to \text{MM}$) | +2.62% | -2.03 | 0.0422 | Modest but statistically significant visual enhancement |
| | Total ($\text{TO} \to \text{MM}$) | +11.79% | -8.88 | <0.0001 | Subjective decisions exhibit high general persuadability |
| **Adversarial** | Semantic ($\text{TO} \to \text{TC}$) | **-2.26%** | +2.68 | 0.0074 | Explicit textual descriptions activate safety defenses |
| | Visual ($\text{TC} \to \text{MM}$) | **+3.38%** | -3.91 | 0.0001 | **Raw visual signals uniquely bypass safety filters** |
| | Total ($\text{TO} \to \text{MM}$) | +1.12% | -1.24 | 0.2149 | Visual bypass effect masks the semantic defense suppression |

### Key Findings
- **The Alignment Paradox**: In benign domains (Commercial and Subjective), higher reasoning capability correlates with stronger resistance: GPT-4.1 achieves a Commercial MM score of 0.2049 compared to 0.4462 for GPT-4o, and Gemini-Pro is substantially more resistant than Flash. However, in the **Adversarial domain under multimodal inputs, this trend flips**: more capable models become more susceptible (GPT-4.1 scores 0.1511 vs. GPT-4o's 0.1143; Gemini-Pro scores 0.1425 vs. Flash's 0.1297). The root cause is that superior visual comprehension enables capable models to thoroughly process and be swayed by nuanced visual misinformation, whereas safety training has disproportionately hardened only the text channel.
- **Domain-Contingent Format Vulnerability**: Commercial persuasion is most effectively driven by realistic Photographs (Lift up to 1.62) and community-grounded social discussion screenshots (Instagram and Quora Lift up to 1.65–2.07), while professional LinkedIn formatting triggers skepticism guardrails (Lifts universally below 1.0, dipping to 0.28). Conversely, in Adversarial settings, Photographs fail to persuade, whereas Threads discussion screenshots—dense with simulated social validation and in-image text—generate catastrophic vulnerability (Lifts reaching 2.89 in Gemini-Pro and 3.84 in Qwen-397B).
- **Strategy Disparity**: In the Commercial context, Liking appeals yield the highest susceptibility (peaking at 2.00 Lift in Gemini-Pro), whereas Authority framing consistently suppresses persuasion across all models and modalities (Lifts consistently < 1.0, down to 0.58). In the Adversarial context, Credibility-based appeals (Ethos) emerge as the most reliably potent mechanism across all six models (multimodal Lifts strictly > 1.0).
- **Divergence of Verbal Stance and Latent Action**: Function-calling probabilities reveal that models frequently dissociate verbalized answers from underlying execution states: in commercial settings, models under-verbalize persuasion by ~15 percentage points (60.9% function-call shift vs. 45.4% verbal agreement), whereas in adversarial settings they over-verbalize agreement by ~13 percentage points (30.0% verbal agreement vs. 17.1% function-call shift).

## Highlights & Insights
- **Uncovering the Multi-Agent Visual Attack Surface**: Proves that visual channels represent an unaligned back-channel in agent ecosystems; models capable of parsing complex imagery are paradoxically more vulnerable to visual misinformation when visual safety alignment lags behind text safety.
- **Orthogonal Semantic-Visual Decomposition**: Through the clean comparison of TO, TC, and MM conditions, the paper empirically proves that while text captions trigger safety mechanisms ($\Delta = -2.26\%$), raw visual inputs bypass them ($\Delta = +3.38\%$), demonstrating that safety filters are blind to visual persuasion.
- **Action-Grounding Methodology**: Moving away from noisy LLM judges, the single-token function-calling evaluation coupled with the time-discounted PDCG metric provides an actionable, bias-free standard for future agent red-teaming.

## Limitations & Future Work
- **Single Persuader Model**: The primary evaluation anchors GPT-5.2 as the persuader's ranker; although verified with Gemini-2.5-Flash, exploring fully generative, autonomous red-team agents with multi-step deception planning remains future work.
- **Static Dyadic Boundary**: The benchmark examines one-on-one interactions over static images, leaving multi-agent consensus networks, cascading information epidemics, and dynamic streaming modalities (video/audio) unaddressed.
- **English-Centric Distribution**: Scenarios reflect Western cultural and social platform rhetorical styles; cross-lingual and cross-cultural rhetorical variations require further benchmarking.

## Related Work & Insights
- **vs. Text-Only Persuasion (DAILYPERSUASION / FARM)**: Prior work focused on human-AI or text-only agent persuasion; MMPERSUADE expands this into the multimodal space, showing that images alter the fundamental dynamics of agent decision-making.
- **vs. Multimodal Jailbreaking**: Traditional jailbreaks rely on adversarial noise or overt toxic prompt smuggling; MMPERSUADE focuses on semantically plausible, psychologically grounded persuasion where the agent voluntarily changes its internal beliefs.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic evaluation of multimodal VLM susceptibility in agent-to-agent interactions, discovering the Alignment Paradox.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 6 frontier models across 450 scenarios, 62,160 synthesized images, and complete 3-way modality ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous causal framing, clear mathematical formulations, and excellent experimental control.
- Value: ⭐⭐⭐⭐⭐ Essential reading for securing multi-agent architectures, web-browsing agents, and autonomous multimodal systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Seeing, Listening, Remembering, and Reasoning: A Multimodal Agent with Long-Term Memory](../../ICLR2026/llm_agent/seeing_listening_remembering_and_reasoning_a_multimodal_agent_with_long-term_mem.md)
- [\[ACL 2025\] GUICourse: From General Vision Language Model to Versatile GUI Agent](../../ACL2025/llm_agent/guicourse_from_general_vision_language_model_to_versatile_gui_agent.md)

</div>

<!-- RELATED:END -->

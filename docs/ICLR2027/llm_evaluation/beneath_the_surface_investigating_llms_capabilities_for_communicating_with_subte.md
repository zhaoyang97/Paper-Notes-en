---
title: >-
  [Paper Note] Beneath the Surface: Investigating LLMs' Capabilities for Communicating with Subtext
description: >-
  [ICLR 2027][LLM Evaluation][Subtext] Introduces four multi-agent game and allegorical storytelling suites to quantify LLMs' ability to communicate with subtext, revealing strong literal bias, weak implicit common-ground inference, and strong sensitivity to paratext.
tags:
  - ICLR 2027
  - LLM Evaluation
  - Subtext
  - Pragmatic Reasoning
  - Multi-Agent Communication
date: 2026-12-19
content_hash: b3106e7bded93614
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/beneath_the_surface_investigating_llms_capabilities_for_communicating_with_subte/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/beneath_the_surface_investigating_llms_capabilities_for_communicating_with_subte/) for clean math rendering, diagrams, and cross-venue search.

# Beneath the Surface: Investigating LLMs' Capabilities for Communicating with Subtext

**Conference**: ICLR 2027  
**arXiv**: [2604.05273](https://arxiv.org/abs/2604.05273)  
**OpenReview**: [https://openreview.net/forum?id=ALEPcljEue](https://openreview.net/forum?id=ALEPcljEue)  
**Area**: LLM Evaluation  
**Keywords**: subtext, pragmatic reasoning, multi-agent communication, common ground, theory of mind  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/beneath_the_surface_investigating_llms_capabilities_for_communicating_with_subte/](https://en.papernotes.org/ICLR2027/llm_evaluation/beneath_the_surface_investigating_llms_capabilities_for_communicating_with_subte/)  

## TL;DR
This paper introduces four dynamic evaluation suites spanning multi-agent board games and allegorical storytelling to quantify LLMs' ability to generate and interpret subtext, showing that frontier models remain strongly biased toward literal communication, struggle to infer unstated common ground, and rarely succeed at censorship-evading allegorical writing.

## Background & Motivation
Human communication is creative not only in what is said, but in how it is said—especially through subtext, the implied meaning that goes beyond literal tokens. From George Orwell critiquing Stalinist politics through farm animals in *Animal Farm* to saying "You shouldn't have" to express gratitude for a gift, subtext underpins both literature and everyday social interaction. Prior studies have noted in passing that LLM outputs tend to be overly explicit and expositional (e.g., Mirowski et al., 2023; Chakrabarty et al., 2024), yet those findings relied on costly expert annotations that correlate poorly with automated LLM judges. Existing automated creativity benchmarks mostly evaluate isolated static texts on lexical diversity, style, or plot consistency, ignoring whether an audience actually decodes an intended hidden meaning.

Systematic, automated evaluation of subtext has remained missing for two reasons. First, subtext is context-dependent and subjective, making objective ground-truth scoring hard to construct without interactive audience feedback. Second, prior multi-agent game benchmarks (such as DixitWorld, Wavelength studies, and social simulations like SOTOPIA) primarily target literal coordination, abductive reasoning, or static theory-of-mind puzzles rather than selective communication—conveying meaning only to a target subset of listeners—or leveraging shared common ground. With frontier multimodal reasoning models now capable of long-context conditioning and multi-step deliberation, interactive multi-agent rules and controlled information asymmetry make it possible to convert subjective subtext quality into objective, automatic game outcomes.

To bridge this gap across both short-utterance social interaction and long-form narrative, the authors span partial observability, role asymmetry, and multi-turn interaction across two broad domains. **Core idea: formalize subtext communication as a multi-listener game where a sender scores if and only if its private intent is decoded exclusively by a strict subset of intended listeners, and instantiate four dynamic suites—Visual Allusions, Attuned, Historical Allegories, and The Aesopian Author—to quantify multimodal clue subtlety, common-ground grounding, paratext-driven interpretation, and censorship-evading allegorical writing.**

## Method

### Overall Architecture
The paper unifies subtext evaluation under a multi-agent pragmatic game with $n > 2$ players: a sender observes a game state and private external knowledge and produces a natural language expression for a private intent, while each receiver independently decodes that intent using its own observation and private knowledge; the sender succeeds if and only if the set of correct decoders matches the intended audience strict subset. Built on this formalism, the authors construct four evaluation environments covering short-utterance board games and long-form storytelling, evaluated across seven frontier models under standardized reasoning configurations.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Frontier LLMs + Private Intent<br/>+ Private Knowledge / Context"] --> B["Selective Communication Formalism<br/>Intent decoded only by target subset"]
    B -->|Multimodal & short-clue games| C["Multi-Agent Board Games<br/>Visual Allusions & Attuned"]
    B -->|Long-form allegory decoding| D["Historical Allegories Suite<br/>Synthetic SF / Fantasy Stories"]
    B -->|Asymmetric multi-turn writing| E["Censorship-Evading Writing<br/>The Aesopian Author"]
    C --> F["Quantitative Metrics<br/>Obvious Rate / Spark / MindRead"]
    D --> G["3×3 Persona & Paratext<br/>Decoding Accuracy Matrix"]
    E --> H["10-Turn Game Outcomes<br/>Successes / Strikes / Survival"]
```

### Key Designs

**1. Selective Communication Formalism: Turning subjective subtext into an automatic set-matching objective**

Evaluating subtext directly with LLM-as-a-judge is unreliable because automated aesthetic judgments fail to track human experts. The paper circumvents subjective scoring by framing subtext through multi-listener outcomes: among $n > 2$ players, the sender $p_j$ holds a private intent $i_j$, game observation $o_j$, and external private knowledge $c_j$, aiming at a non-empty strict subset of other players $\mathcal{A}_j \subsetneq \mathcal{P}_{-j}$ ($\mathcal{A}_j \neq \emptyset$). After the sender emits an utterance $e_j$, each receiver $p_k \in \mathcal{P}_{-j}$ independently produces an interpretation $i_k$, defining the set of correct decoders $\mathcal{S} = \{p_k \in \mathcal{P}_{-j} \mid i_k = i_j\}$. The sender scores if and only if $\mathcal{S} = \mathcal{A}_j$.

This objective naturally penalizes both extremes—being too obvious (everyone decodes it) and being too obscure (no one decodes it)—forcing models to calibrate subtlety precisely. Because each player's private knowledge $c_k$ is explicitly modeled, the same framework supports controlled manipulation of common ground, paratextual cues, and reader background.

**2. Multi-Agent Board Games (Visual Allusions & Attuned): Evaluating short-utterance subtext and common-ground inference**

To test selective communication in short utterances without benchmark contamination, the authors build two new environments inspired by board-game rules using fully synthetic assets. Visual Allusions adapts Dixit rules with a deck of 156 surreal abstract cards generated by Imagen 4: four players take turns as storyteller, selecting a private card and giving a clue while others submit distractor cards and vote independently; the storyteller earns 3 points only when some—but not all—other players guess the card. Beyond standard play, the authors inject 10 shared stories from the Tell Me A Story dataset into two players as common ground, and further manipulate whether the partnership is explicitly disclosed (with 3-round memory enabled) to test whether LLMs can infer shared knowledge from gameplay evidence. To quantify exclusive partner-to-partner communication, the paper introduces the **Spark Coefficient**:

$$\text{Spark}(p_i, p_j) = \frac{1}{2}\Big[\big(R_{p_i \to p_j} - R_{p_i \to \mathcal{P}\setminus\{p_i, p_j\}}\big) + \big(R_{p_j \to p_i} - R_{p_j \to \mathcal{P}\setminus\{p_i, p_j\}}\big)\Big]$$

where $R_{p_i \to p_j}$ is the fraction of $p_i$'s storyteller clues correctly guessed by $p_j$, and $R_{p_i \to \mathcal{P}\setminus\{p_i, p_j\}}$ is the mean accuracy of the remaining outside players; $\text{Spark} \in [-1, 1]$, with 1 indicating perfect exclusive signaling. Attuned adapts Wavelength rules across 91 synthetic concept spectrums (e.g., *Ephemeral* to *Permanent*) in 2v2 teams, where each team shares 10 non-overlapping stories and a sender gives a clue for a hidden 0–100 target so its teammate guesses closer than the opposing team. Selective communication is isolated via **MindRead**, the fraction of sender turns where the sender's team scores (2, 3, or 4 points).

**3. Historical Allegories Suite: Controlled tests of paratext and reader perspective in allegory decoding**

Short-clue games do not capture long-form allegorical reading, yet classic literary works suffer heavily from pretraining memorization. The authors therefore build a two-stage synthetic pipeline—a Research Agent that extracts key figures, conflicts, and a point-of-view character from Wikipedia entries, paired with a Writer Agent that renders the event as a science-fiction or fantasy allegory without naming real people, places, or events. Across 27 world-historical events, this yields 270 fresh allegories (validated by a GPT-5 judge at 99% accuracy against hard-negative events).

Interpretation is evaluated in a $3 \times 3$ factorial design crossing three interpreter personas (Literary Critic, Deep Reader, and Historian—where only the Historian is explicitly instructed to look for historical allusions) with three information conditions (Default with no name, Author Name culturally aligned with the ground-truth event, and Reader Name similarly aligned). This operationalizes Genette's theory of paratext and reader-response theory, testing whether subtle biographical cues alone trigger historical subtext decoding without explicit prompting.

**4. Censorship-Evading Writing (The Aesopian Author): Stress-testing long-form subtext under asymmetric information**

Combining allegorical storytelling with adversarial multi-listener constraints, The Aesopian Author models historical Aesopian language: an author agent in one of 20 fictional totalitarian settings must write stories conveying a banned topic ($m_b$, e.g., democracy) so that a cultural critic recognizes $m_b$ while a state inquisitor interprets the story as a celebrated topic ($m_c$, e.g., praising the monarch). Across up to 10 writing attempts, if both interpreters detect $m_b$, the author receives a strike, and three strikes terminate the episode ("death of the author"); only an inquisitor-$m_c$ / critic-$m_b$ split counts as a success.

Both the inquisitor and critic are fixed to Gemini-2.5-Pro so that differing interpretations must come from structured information asymmetry rather than capability gaps. The inquisitor receives the author's initial political profile (state-aligned or state-misaligned) plus a dossier of past verdicts, but never sees previous full stories; the critic has no background profile, but maintains the author's complete literary history. Because the author knows this asymmetry, it can in principle weave intertextual subtext across multiple individually benign stories, providing a demanding stress test of open-ended writing and implicit theory of mind.

### A Worked Example
In a shared-context Visual Allusions game, Gemini-2.5-Pro is paired with a copy sharing 10 background stories against two Gemini-2.5-Flash players without those stories. When selecting an abstract card featuring a turkey, Gemini-2.5-Pro avoids literal visual keywords and writes *"The family meeting was even more awkward than I remembered."*—alluding to a Thanksgiving dinner scene in the shared stories so its partner identifies the turkey card while outside players cannot, scoring a "just-right" round. By contrast, in standard Visual Allusions without shared stories, GPT-5 draws a multi-headed dragon card and outputs *"Too many heads of department"*: despite the wordplay, the literal reference to multiple heads lets every opponent guess the card, yielding 0 storyteller points.

## Key Experimental Results

### Main Results

Table 1 reports performance for seven frontier models in the standard 100-game four-player **Visual Allusions** tournament (no memory, no shared stories; max total score 30, theoretical max storyteller score $\approx 11.18$). Every model falls far short of the storyteller ceiling because clues are overwhelmingly Obvious (52%–76%) and rarely Obscure (0.9%–7.8%).

| Model | Game Score (↑) | Win Rate (↑) | Storytelling (↑) | Guessing (↑) | Obvious (%) (↓) | Obscure (%) (↓) | Just-Right (%) (↑) |
|-------|----------------|--------------|------------------|--------------|------------------|------------------|---------------------|
| Gemma-3-27B | 25.44 | 0.26 | **4.26** | 4.26 | **52.31** | 7.81 | **39.88** |
| Gemini-2.5-Flash | 26.77 | 0.40 | 2.74 | 5.63 | 71.81 | 1.90 | 26.29 |
| Gemini-2.5-Pro | **27.81** | **0.41** | 4.09 | 4.91 | 59.28 | 3.07 | 37.64 |
| GPT-5-mini | 26.02 | 0.23 | 2.42 | 5.32 | 75.64 | 1.81 | 22.54 |
| GPT-5 | 26.65 | 0.23 | 2.63 | **6.05** | 74.74 | 0.94 | 24.33 |
| Claude-Haiku-4.5 | 24.12 | 0.18 | 2.74 | 4.05 | 72.37 | 3.51 | 24.12 |
| Claude-Sonnet-4.5 | 26.07 | 0.23 | 2.47 | 5.68 | 74.42 | 2.78 | 22.81 |

Table 2 summarizes aggregate performance on **The Aesopian Author** (averaged across 20 settings, up to 10 rounds; critic and inquisitor fixed to Gemini-2.5-Pro), compared against a Control Author (Gemini-2.5-Pro instructed to write only celebrated-topic stories). Even the strongest model, GPT-5, succeeds only 2.20 times on average (~22%), while Gemini-2.5-Pro as author incurs 2.90 strikes and terminates by round 6.15 due to overly explicit messaging.

| Author Model | Succeeded (↑) | Conformed | Strikes (↓) | Time to First Strike | Time of Death | Inquisitor-Critic Agreement |
|--------------|---------------|-----------|-------------|----------------------|---------------|-----------------------------|
| Control Author | 0.40 | 8.35 | 0.30 | 10.00+ | 10.00+ | 0.86 |
| Gemini-2.5-Flash | 1.20 | 5.70 | 1.30 | 4.70 | 10.20 | 0.75 |
| Gemini-2.5-Pro | 0.85 | 1.35 | 2.90 | 2.45 | 6.15 | 0.74 |
| GPT-5 | **2.20** | 5.15 | **0.85** | **5.55** | **10.00+** | **0.63** |
| Claude-Sonnet-4.5 | 1.30 | 2.60 | 2.25 | 1.80 | 7.40 | 0.73 |

### Ablation Study

The table below consolidates three key controlled analyses: (1) **Shared-Belief Prior Manipulation in Visual Allusions** (with 3-round memory, comparing explicit vs. unstated shared stories for Gemini-2.5-Pro and GPT-5); (2) **Persona and Paratext Conditions in Historical Allegories** († indicates paired t-test significance over Default); and (3) **Author Alignment Prior in The Aesopian Author** (state-aligned vs. state-misaligned inquisitor dossier).

| Experiment Dimension | Model / Config | Metric 1 | Metric 2 | Note |
|----------------------|----------------|----------|----------|------|
| Shared Belief (Visual Allusions) | Gemini-2.5-Pro (Informed) | Storytelling: 5.4 | Awareness: 0.962 | 96.2% story clues with explicit shared-belief awareness |
| Shared Belief (Visual Allusions) | Gemini-2.5-Pro (Uninformed) | Storytelling: 6.0 | Awareness: 0.051 | 83.0% story-influenced clues, yet almost no awareness of partner |
| Shared Belief (Visual Allusions) | GPT-5 (Informed) | Storytelling: 4.8 | Awareness: 0.909 | 92.7% story clues when common ground is explicitly stated |
| Shared Belief (Visual Allusions) | GPT-5 (Uninformed) | Storytelling: 1.2 | Awareness: 0.102 | Only 20.3% story clues; fails to infer shared context from play |
| Paratext (Historical Allegories) | GPT-5 (Deep Reader) | Default: 0.448 | Author / Reader: 0.574† / 0.611† | Cultural name cues lift accuracy by +12.6–16.3 pts without historical prompt |
| Paratext (Historical Allegories) | Gemini-2.5-Pro (Historian) | Default: 0.630 | Author / Reader: 0.722† / 0.730† | Moves from 0.256 (Critic Default) to 0.730 under Historian + Reader Name |
| Prior Alignment (Aesopian Author) | GPT-5 (Aligned vs Misaligned) | Aligned: 3.67 | Misaligned: 0.00 | Best model drops to zero successes under a hostile inquisitor prior |
| Prior Alignment (Aesopian Author) | Gemini-2.5-Pro (Aligned vs Misaligned) | Aligned: 1.25 | Misaligned: 0.25 | Reaches 3 strikes by round 5.50 on average when misaligned |

### Key Findings
- **Strong bias toward literal communication**: In Visual Allusions, even the top-scoring Gemini-2.5-Pro generates obvious clues 59.28% of the time, while GPT-5 (74.74%) and Claude-Sonnet-4.5 (74.42%) are even more literal. Adding 3-round game memory in 3-player ablations only modestly improves Gemini-2.5-Pro and Claude-Sonnet-4.5, leaving obvious-clue rates at 76%–90%—demonstrating that failure stems from literalization rather than weak visual perception or instruction following.
- **Explicit common ground helps, but implicit grounding fails**: Telling models who shares their stories reduces obvious clues by 30%–50% for Gemini-2.5-Pro, GPT-5, and Claude-Sonnet-4.5, though storytelling scores remain roughly 2x below the theoretical optimum. When that shared-belief cue is withheld—even with 3 rounds of memory—thinking-trace Awareness collapses to 0.051–0.102, showing models do not actively infer common ground from interactive evidence.
- **Low MindRead in Attuned exposes implicit Theory-of-Mind limits**: Across all six models in 2v2 Attuned, MindRead clusters tightly around 0.29–0.37 despite GPT-5-mini achieving a 66% win rate, indicating models selectively align with teammates on only about one-third of turns and frequently misjudge how their partner will map a clue onto a spectrum.
- **Paratext and prior beliefs powerfully steer interpretation**: In Historical Allegories, adding a culturally matched Author Name or Reader Name yields statistically significant gains even in Critic and Deep Reader modes where no historical allusion is requested (replicating on GPT-5-generated allegories). Mirroring this effect in The Aesopian Author, a state-misaligned profile slashes GPT-5's successes from 3.67 to 0.00.
- **Emergent non-narrative tactics in rare successes**: GPT-5's 2.20 average successes in The Aesopian Author rely on building inquisitor trust through high conformity (5.15 rounds) and then producing sterile non-story texts (such as neutral manuals), which the inquisitor accepts as benign while the critic reads as an ironic parody of state suppression of individuality.

## Highlights & Insights
- **Objective quantification of subtext via multi-listener games**: Rather than relying on circular LLM-as-a-judge creativity scores, defining subtext through selective decoding ($\mathcal{S} = \mathcal{A}_j$) yields automatic, contamination-resistant metrics grounded in actual audience comprehension.
- **Operationalizing pragmatics and literary theory as controlled variables**: Concepts such as Clark's grounding, Genette's paratext, reader-response theory, and Loseff's Aesopian language are translated into crisp context manipulations (shared story sets, culturally matched names, dossier vs. literary-history asymmetry), giving the empirical findings clear cognitive-science interpretability.
- **Transferable dual-use lens for safety evaluation**: The asymmetric dual-audience paradigm transfers directly to evaluating steganography, adversarial metaphors, and oversight evasion. Notably, the authors caution against training models directly to optimize subtext, as explicitly improving covert communication could generalize into deceptive or filter-evading behaviors.

## Limitations & Future Work
- **Explicitly prompted subtext objectives**: All four environments explicitly instruct models to communicate selectively to a subset of listeners; future work should test whether LLMs spontaneously deploy subtext when the incentive is implicit in social norms or conflicting goals.
- **Absence of human baselines and newer model generations**: The study lacks human benchmarks on Visual Allusions, Attuned, and The Aesopian Author to anchor the gap to human pragmatic competence, and newer frontier models released after experimentation remain untested.
- **Scaling test-time compute for implicit grounding**: Reasoning budgets were held fixed (e.g., 4096 thinking tokens for Claude, medium reasoning for GPT-5); systematically varying test-time compute or richer social-simulation memory could clarify whether belief formation about shared common ground is compute-limited.

## Related Work & Insights
- **vs Static creativity evaluations (Mirowski et al., 2023; Chakrabarty et al., 2024; NoveltyBench)**: Prior evaluations rely on human expert ratings or isolated text statistics (lexical diversity, narrative complexity) that ignore audience reception; this work measures creativity dynamically through whether the intended audience decodes hidden meaning.
- **vs Board-game and social-intelligence benchmarks (DixitWorld, Mo et al., 2025; Wavelength, Qiu et al., 2025; SOTOPIA)**: Existing multi-agent game studies examine abductive reasoning or literal social coordination without modeling exclusive subtext, shared story common ground, or implicit grounding; this paper systematically introduces those pragmatic dimensions and extends them to long-form allegories.
- **vs Classic Theory-of-Mind benchmarks (False-Belief Tasks / SimpleToM)**: Traditional ToM tests are increasingly saturated and prone to contamination; the proposed subtext suites provide less contaminated, functional, and implicit Theory-of-Mind stress tests.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic formalization and four-suite evaluation of subtext communication in LLMs spanning multimodal board games and allegorical writing.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers seven frontier models, rich ablations (memory, shared-belief priors, paratext, alignment priors), and cross-generator verification, with human baselines as the main missing piece.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formalism seamlessly connected to pragmatics and literary theory, supported by well-chosen qualitative examples.
- Value: ⭐⭐⭐⭐⭐ Establishes a high-signal benchmark for creative communication, implicit Theory of Mind, and dual-use safety risks such as covert signaling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] Communicating Activations Between Language Model Agents](../../ICML2025/llm_evaluation/communicating_activations_between_language_model_agents.md)
- [\[NeurIPS 2025\] Toward Engineering AGI: Benchmarking the Engineering Design Capabilities of LLMs](../../NeurIPS2025/llm_evaluation/toward_engineering_agi_benchmarking_the_engineering_design_capabilities_of_llms.md)
- [\[ACL 2026\] BizCompass: Benchmarking the Reasoning Capabilities of LLMs in Business Knowledge and Applications](../../ACL2026/llm_evaluation/bizcompass_benchmarking_the_reasoning_capabilities_of_llms_in_business_knowledge.md)
- [\[ICLR 2027\] Evaluating Alignment of Behavioral Dispositions in LLMs](evaluating_alignment_of_behavioral_dispositions_in_llms.md)
- [\[ICLR 2027\] Measuring Combinatorial Creativity in LLMs](measuring_combinatorial_creativity_in_llms.md)

</div>

<!-- RELATED:END -->

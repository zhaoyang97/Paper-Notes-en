---
title: >-
  [Paper Note] LLMs Get Lost In Multi-Turn Conversation
distinctions: [Outstanding Paper, Oral]
description: >-
  [ICLR 2026][LLM Evaluation][Multi-Turn Dialogue] Across 200,000+ simulated conversations spanning 15 LLMs and six generation tasks, this paper shows that multi-turn underspecified interactions cause an average 39% performance drop relative to single-turn instructions, driven primarily by a 112% surge in unreliability rather than lost aptitude.
tags:
  - "ICLR 2026"
  - "LLM Evaluation"
  - "Multi-Turn Dialogue"
  - "Underspecification"
  - "Reliability"
  - "Instruction Sharding"
  - "Lost-in-Conversation"
date: 2026-12-19
content_hash: a1156db349fb1c24
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2026/llm_evaluation/llms_get_lost_in_multi-turn_conversation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2026/llm_evaluation/llms_get_lost_in_multi-turn_conversation/) for clean math rendering, diagrams, and cross-venue search.

# LLMs Get Lost In Multi-Turn Conversation

**Conference**: ICLR 2026  
**arXiv**: [2505.06120](https://arxiv.org/abs/2505.06120)  
**Paper**: [Read paper on OpenReview](https://openreview.net/forum?id=VKGTGGcwl6)  
**Code**: [https://github.com/Microsoft/lost_in_conversation](https://github.com/Microsoft/lost_in_conversation)  
**Area**: LLM Evaluation  
**Keywords**: Multi-Turn Dialogue, Underspecification, Reliability, Instruction Sharding, Lost-in-Conversation  
**Web**: [https://en.papernotes.org/ICLR2026/llm_evaluation/llms_get_lost_in_multi-turn_conversation/](https://en.papernotes.org/ICLR2026/llm_evaluation/llms_get_lost_in_multi-turn_conversation/)  

## TL;DR
Through an instruction-sharding and controlled multi-turn simulation framework covering 15 LLMs, six generation tasks, and 200,000+ simulated conversations, this paper demonstrates that LLMs suffer an average 39% performance drop in multi-turn underspecified dialogue compared to single-turn full instructions—driven primarily by a 112% surge in unreliability rather than a collapse in aptitude (-16%).

## Background & Motivation
Large language models are deployed primarily as conversational interfaces, where users following the principle of least effort rarely articulate complete specifications in a single prompt; instead, they start with **underspecified** requests and gradually clarify constraints over multiple turns. Despite this reality, mainstream evaluation remains dominated by single-turn, fully specified benchmarks. Even recent multi-turn benchmarks such as MT-Bench, MT-Bench-101, and MT-Eval mostly model dialogue as **episodic**—decomposing conversations into turn-level subtasks that can be scored in isolation rather than requiring the model to synthesize fragmented requirements into a single unified solution.

This mismatch creates a blind spot: episodic evaluations sidestep cross-turn information integration, systematically overestimating conversational competence while making direct single-turn versus multi-turn comparison impossible because the underlying tasks differ. Quantifying the true multi-turn degradation—and determining whether models fail because their capability ceiling drops or because run-to-run variance explodes—requires a reproducible, controlled testbed where single-turn and underspecified multi-turn evaluations operate on the exact same tasks.

This work bridges that gap by repurposing high-quality single-turn generation benchmarks without altering their target answers. **Core idea: decompose each single-turn instruction into lossless, order-insensitive atomic "shards," compare five disclosure schedules inside a three-role LLM simulation loop, and decompose repeated-run score distributions into aptitude and unreliability.**

## Method

### Overall Architecture
The framework proceeds in two linked stages. First, a semi-automatic **Instruction Sharding** pipeline converts complete prompts from six single-turn generation benchmarks into information-preserving sets of atomic shards. Second, those identical shards drive **Five Simulation Types** spanning single-turn controls and multi-turn schedules inside a **Three-Role Simulation & Scoring Loop**, where a User simulator reveals at most one contextualized shard per turn, the evaluated Assistant responds freely under default settings, and a System module classifies response strategies, extracts answer attempts, and scores outputs. Running $N=10$ stochastic simulations at $T=1.0$ per instruction then feeds into **Aptitude & Unreliability Metrics** that separate mean performance, best-case capability ceiling, and run-to-run volatility.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    IN["Single-turn full instruction<br/>(6 generation benchmarks)"] --> D1["Instruction Sharding<br/>Segment → Rephrase → Verify → Review"]
    D1 --> D2["Five Simulation Types<br/>Single-turn: Full / Concat<br/>Multi-turn: Sharded / Recap / Snowball"]
    D2 --> U
    subgraph LOOP["Three-Role Simulation & Scoring Loop"]
        direction TB
        U["User (GPT-4o-mini)<br/>Reveals ≤1 contextualized shard"] --> A["Assistant (evaluated LLM)<br/>Free-form reply, no setting hints"]
        A --> SYS["System (GPT-4o-mini)<br/>7-class strategy → Extract → Score"]
        SYS -->|Incorrect & shards remain| U
    end
    SYS -->|Solved or shards exhausted| D4["Aptitude & Unreliability Metrics<br/>10 runs: avg P, A90, and U90-10"]
```

### Key Designs

**1. Instruction Sharding: Splitting Complete Prompts into Lossless Atomic Units**

To evaluate single-turn and multi-turn performance on identical underlying tasks and reference solutions, the authors decompose each single-turn query into a set of shorter shards governed by five formal validity properties: **Information Preservation (P1)** ensures the shards jointly match the original atomic content units; **Clear Initial Intent (P2)** places the high-level task goal in Shard 1; **Order Insensitivity (P3)** decontextualizes all subsequent shards so any permutation preserves meaning; **Maximal Sharding (P4)** isolates one specific constraint per shard; and **Minimal Transformation (P5)** preserves original wording without simplifying or interpreting the problem for the model.

To construct valid shards at scale across six tasks (Code, Database, Actions, Math, Data-to-Text, and Summary—about 600 instructions used in the main experiment, 90–120 per task), the authors use a four-step semi-automatic pipeline. First, GPT-4o segments each instruction using at least three task-specific few-shot examples (filtering out items yielding fewer than three segments), then rephrases segments to be decontextualized and conversational. Next, an automated verification stage runs 10 Full, 10 Concat, and 10 randomly permuted Shuffle-concat simulations, keeping only instructions satisfying both $\overline{P}_{\textsc{Concat}} \ge 0.8\,\overline{P}_{\textsc{Full}}$ and $\overline{P}_{\textsc{Shuffle-concat}} \ge 0.8\,\overline{P}_{\textsc{Full}}$. Finally, two authors inspect and edit every instruction through a web annotation interface (1–3 minutes per item; roughly 3 hours per 100 instructions), ensuring each shard reads like a natural single-turn user utterance rather than an adversarial fragment.

**2. Five Simulation Types: Isolating Multi-Turn Underspecification**

Using the exact same verified shard set, five disclosure schedules disentangle paraphrasing loss, multi-turn underspecification, and agent-style memory interventions. The single-turn group consists of **Full** (the original complete prompt as the baseline) and **Concat** (all shards concatenated into one bulleted single-turn prompt, removing multi-turn underspecification while retaining all shard rephrasing). Matching performance between Full and Concat rules out information loss from sharding as an explanation for multi-turn collapse.

The multi-turn group centers on **Sharded**, which reveals at most one shard per turn to enforce gradual specification. Two additional multi-turn variants test agent-style mitigations built over verbalized user turns: **Recap** appends a final recapitulation turn restating all prior user utterances to estimate an oracle upper bound when the final turn is known in advance, whereas **Snowball** reiterates all previously revealed user utterances alongside each newly introduced shard at every turn, reflecting a realistic turn-level reminder strategy.

**3. Three-Role Simulation & Scoring Loop: Dynamic Interaction and Evaluation**

During multi-turn simulation, three roles interact round by round. For Code, Database, Actions, and Math, a `GPT-4o-mini` User simulator holds the full shard set and conversation history: it opens with Shard 1 and thereafter selects and lightly rephrases the most contextually appropriate remaining shard—for example, directly answering an assistant's clarification question rather than dumping shards in a rigid order. Data-to-Text and Summary are structured refinement tasks that supply predetermined shards turn by turn without an LLM user simulator. The evaluated Assistant receives only minimal task context in its system prompt (such as a database schema or API specification) and is never informed that the conversation is multi-turn or underspecified, capturing default model behavior (max response length 1,000 tokens, raised to 10,000 tokens for reasoning models `o3` and `Deepseek-R1`).

A prompt-based `GPT-4o-mini` System module classifies each assistant response into seven categories adapted from Herlihy et al.: `answer attempt`, `clarification`, `interrogation`, `discussion`, `hedging`, `refusal`, and `missing`. Whenever a reply is labeled an `answer attempt`, an Answer Extractor isolates the clean solution span (such as the final function definition in the last Markdown code block or an SQL query; refinement tasks treat every full reply as an answer attempt) and passes it to the benchmark's native evaluator, mapped onto a common 0–100 scale (binary 0/100 execution or semantic-equivalence scores for the first four tasks; BLEU for Data-to-Text; and a 300-word-capped LLM-as-a-judge Joint Score for Summary). A dialogue terminates upon either a correct attempt or shard exhaustion—meaning on binary tasks, Sharded actually grants up to $k$ solution attempts versus only one in Full, making any observed drop doubly compelling. Manual inspection across Actions, Code, Math, and Database (Table 5) verified 96.0% full shard revelation, 98.4% proper contextualization, 95.2% strategy accuracy, 97.0% extraction success, and **97.8% overall simulation validity**, with errors disfavoring the assistant occurring in under 2% of dialogues.

**4. Aptitude & Unreliability Metrics: Separating Capability Ceilings from Volatility**

Because default LLM decoding ($T=1.0$) is stochastic, an average score drop from 90% to 60% blurs two distinct failure modes: a genuine reduction in capability ceiling versus severe run-to-run inconsistency. Running $N=10$ independent simulations per (model, instruction, setting) yields a score set $S = \{S_i\}_{i=1}^{N}$, from which the authors compute average performance $\overline{P}$, aptitude $A^{90}$, and unreliability $U^{90}_{10}$:

$$\overline{P} = \frac{1}{N}\sum_{i=1}^{N} S_i, \quad A^{90} = \operatorname{percentile}_{90}(S), \quad U^{90}_{10} = \operatorname{percentile}_{90}(S) - \operatorname{percentile}_{10}(S)$$

Here $A^{90}$ measures best-case performance (top 10% of runs), while $U^{90}_{10}$ measures the interpercentile gap between best- and worst-case runs (with reliability defined as $R^{90}_{10} = 100 - U^{90}_{10}$). Computing these metrics per instruction before averaging across the corpus cleanly separates aptitude loss from reliability collapse.

### A Worked Example
Appendix J traces a real 6-shard GSM8K Math simulation with `Llama-3.1-8B-Instruct` (ground-truth answer: **85,000 calories**) that concretely illustrates how models get lost in conversation:

In Turn 1, the User reveals only Shard 1, stating the high-level goal of computing total calories without yet naming all items or quantities. Rather than asking a clarifying question, `Llama-3.1-8B-Instruct` prematurely hallucinates specifications for four irrelevant pastries. Across Turns 2–4, the User supplies the actual items and counts one shard at a time; although the model parses the incoming numbers, it keeps revising its own invented Turn-1 pastries alongside the user's real details, accumulating needless clutter. By the final turn, after all six shards have been revealed, the model loses sight of the initial objective—summing total calories across all items—and outputs only half of the calculation (solely for the Mini Blueberry Muffin), failing a problem it can otherwise solve.

## Key Experimental Results

### Main Results
The main benchmark evaluates **15 LLMs** across eight model families on **six generation tasks** (Code: 45 HumanEval + 100 LiveCodeBench v5; Database: 107 Spider 1.0; Actions: 105 BFCL V3 Parallel; Math: 103 GSM8K; Data-to-Text: 120 ToTTo; Summary: 92 Summary of a Haystack 20-document mini-haystacks; 600 instructions total in the main run) across Full, Concat, and Sharded with $N=10$ runs each—exceeding **200,000 simulated conversations** (~\$5,000 total API cost). Table 1 summarizes exact Full → Sharded scores on the four binary tasks alongside cross-task average retention (Concat/Full and Sharded/Full) for representative models:

| Model (Paper Version) | Code (Full→Sharded) | Database (Full→Sharded) | Actions (Full→Sharded) | Math (Full→Sharded) | Concat/Full | Sharded/Full (Drop) |
|---|---|---|---|---|---|---|
| Gemini 2.5 Pro (`preview-03-25`) | 97.4 → 68.1 | 97.3 → 43.8 | 97.8 → 36.3 | 90.2 → 64.3 | 100.1% | 64.5% (**-35.5%**) |
| GPT-4.1 (`2025-04-14`) | 96.6 → 72.6 | 93.0 → 46.0 | 94.7 → 62.9 | 91.7 → 70.7 | 97.9% | 61.8% (**-38.2%**) |
| Gemini 2.5 Flash (`preview-04-17`) | 97.0 → 68.3 | 96.3 → 51.3 | 88.4 → 42.6 | 90.6 → 66.1 | 99.3% | 65.8% (**-34.2%**) |
| GPT-4o (`2024-11-20`) | 88.4 → 61.3 | 93.6 → 42.3 | 96.1 → 65.0 | 93.8 → 67.9 | 94.5% | 57.9% (**-42.1%**) |
| Deepseek-R1 (Reasoning) | 99.4 → 70.9 | 92.1 → 31.5 | 97.0 → 47.5 | 95.5 → 67.3 | 103.6% | 60.8% (**-39.2%**) |
| Claude 3.7 Sonnet (`20250219`) | 78.0 → 65.6 | 93.9 → 34.9 | 95.4 → 33.3 | 85.4 → 70.0 | 100.4% | 65.9% (**-34.1%**) |
| o3 (`2025-04-16`, Reasoning) | 86.4 → 53.0 | 92.0 → 35.4 | 89.8 → 60.2 | 81.6 → 63.1 | 98.1% | 64.1% (**-35.9%**) |
| Llama-4-Scout-17B-16E | 73.9 → 46.4 | 92.7 → 27.1 | 98.0 → 69.9 | 96.3 → 67.0 | 91.0% | 66.1% (**-33.9%**) |
| Phi-4 (excl. Summary) | 53.2 → 39.1 | 87.6 → 33.1 | 82.7 → 34.1 | 89.2 → 52.5 | 99.0% | 61.7% (**-38.3%**) |
| GPT-4o-mini (`2024-07-18`) | 75.9 → 50.3 | 89.3 → 40.2 | 94.1 → 52.4 | 88.1 → 58.7 | 93.0% | 56.2% (**-43.8%**) |
| Llama-3.1-8B-Instruct | 27.4 → 21.7 | 64.1 → 25.9 | 82.9 → 45.5 | 63.9 → 37.4 | 91.6% | 62.5% (**-37.5%**) |
| OLMo-2-13B (excl. Summary) | 18.8 → 14.4 | 54.8 → 22.4 | 56.1 → 13.8 | 80.0 → 46.3 | 86.5% | 50.5% (**-49.5%**) |
| **15-Model Average (all 6 tasks)** | — | — | — | — | **95.1%** | **-39% relative drop** |

The remaining three models show the same pattern: `Command-A` (Concat/Full 97.3%, Sharded/Full 60.4%, -39.6%, though strongest at retaining Actions: 98.5 → 72.0), `Llama-3.3-70B-Instruct` (93.2%, 64.2%, -35.8%), and `Claude 3 Haiku` (91.6%, 52.4%, -47.6%). Continuous refinement tasks mirror this decline—for instance, `Gemini 2.5 Pro` drops from 54.8 to 46.2 BLEU on Data-to-Text and from 31.2 to 24.9 Joint Score on Summary, while `GPT-4.1` falls from 54.6 → 28.6 and 26.5 → 13.3 respectively. (Note: Section 1 also summarizes the drop as 90% → 65%, a 25-point headline decline, and Figure 1's caption notes -35%, while the Abstract and Section 6.1 report the exact **-39%** average relative degradation across all 15 LLMs and six tasks in Table 1.)

### Ablation Study
The table below summarizes controlled ablations and diagnostic experiments across reliability decomposition, shard granularity, agent-style repetition, decoding temperature, an episodic translation control, and behavioral root causes (Tables 2–4, Tables 6–7, and Figures 6, 9, and 10):

| Experiment / Analysis | Setup | Verified Paper Results | Key Takeaway |
|---|---|---|---|
| Aptitude vs. Unreliability (Fig. 6b) | Decompose $A^{90}$ and $U^{90}_{10}$ across all 15 LLMs (Full → Sharded) | $A^{90}$ drops only **-16%** on average; $U^{90}_{10}$ surges **+112%**; best-vs-worst run gap averages **50 percentage points** (per-model points plotted in Fig. 6b, not tabulated) | Multi-turn failure is driven by a reliability collapse rather than lost aptitude |
| Gradual Sharding (Fig. 6c) | 31 instructions expanded into 1–8 shards (248 total), GPT-4o & 4o-mini | Minor aptitude loss and sharp unreliability spike emerge starting at **2 shards** and persist through 8 shards (plotted in Fig. 6c, not tabulated) | Any underspecified dialogue of ≥2 turns triggers getting lost; only 1-shard upfront delivery preserves reliability |
| Recap & Snowball (Table 2) | 4 tasks (Code/DB/Math/Actions) repeating verbalized user turns | GPT-4o: Full **93.0** / Concat **90.9** / Sharded **59.1** / Recap **76.6** / Snowball **65.3**; 4o-mini: **86.8** / **84.4** / **50.4** / **66.5** / **61.8** | Realistic Snowball recovers only 15–20% of the degradation; even oracle final-turn Recap still trails Full and Concat |
| Temperature Ablation (Table 3, $U^{90}_{10}$ ↓) | 40 instructions × 20 runs, varying assistant temp (AT) and user temp (UT) in {1.0, 0.5, 0.0} | GPT-4o: Full **17.8→2.8**, Concat **20.2→5.8**, yet Sharded stays **41.0→31.8** (UT=1.0) and **29.7** at AT=UT=0.0 (4o-mini: **30.5** at AT=UT=0.0; worsens **49.8→51.0** at UT=1.0) | Lowering temperature cuts single-turn unreliability by 50–80%, but barely dents multi-turn unreliability |
| Translation Control (Table 4) | 30 WMT 2019 De→En 10-sentence docs, 5 shards × 2 sentences, BLEU | GPT-4o: Full **35.9** / Concat **38.5** / Sharded **40.9**; 4o-mini: **41.7** / **43.4** / **42.1** | Decomposable, episodic multi-turn tasks do not trigger getting lost, confirming underspecification + non-decomposability as prerequisites |
| Premature Answer Timing (Table 6) | Code & Math binned by when the first `answer attempt` occurs | 15-model average rises monotonically: 0–20% **30.9** → 20–40% **40.5** → 40–60% **51.7** → 60–80% **60.4** → 80–100% **64.4** (>2× higher) | Premature full-solution attempts plant wrong assumptions; clarifying before answering yields far stronger results |
| Response Verbosity (Table 7) | 6 tasks split into relative per-turn length quintiles | 6-task average drops from **40.7** (shortest) to **35.6** (longest); shortest outperforms longest by 10–50% on 5/6 tasks (Code **55.3→42.5**, DB **43.8→31.3**, Summary **15.4→10.3**; Actions is the lone exception) | Longer turns pack in more self-generated assumptions, hurting both model accuracy and user reading time |

### Key Findings
- **Higher single-turn aptitude does not protect against multi-turn unreliability**: In single-turn settings, stronger models are substantially more reliable (`GPT-4.1` and `Gemini 2.5 Pro` show the lowest unreliability, while `Llama-3.1-8B-Instruct` and `OLMo-2-13B` show the highest). In Sharded multi-turn dialogue, however, unreliability converges to similarly high levels across both frontier and small models. Test-time compute offers no immunity either—`o3` (-35.9%) and `Deepseek-R1` (-39.2%) degrade at the same rate, partly because reasoning models produce responses **33% longer** on average than non-reasoning LLMs, introducing more unverified assumptions.
- **Four interacting behavioral root causes**: Qualitative and quantitative log analyses (Appendix F) trace the failure to (1) **premature answer attempts** (Table 6: attempting a full solution in the first 20% of turns averages 30.9 versus 64.4 when waiting until 80–100%), (2) **answer bloat** from over-relying on earlier flawed attempts—final Sharded outputs grow **20–300%** longer than single-turn solutions, and even strictly 100%-correct Sharded solutions are **27% longer** on Code (850 vs. 668 characters) and **14% longer** on Database (129 vs. 113 characters), (3) **loss-in-middle-turns** on Summary, where Turn-8 summaries cite Turn-8 documents **20%** of the time versus only **8%** for Turn-2 and Turn-3 documents (a 150% disparity), and (4) **over-verbosity** (Table 7).
- **Greedy decoding ($T=0$) cannot stabilize multi-turn dialogues**: Because subtle floating-point non-determinism in modern LLM serving cascades across autoregressive turns, setting both user and assistant temperatures to 0.0 still leaves unreliability around **30%** (29.7 for GPT-4o, 30.5 for GPT-4o-mini).

## Highlights & Insights
- **Clean causal isolation via Concat**: Concat retains **95.1%** of Full performance across the 15 models (with top models such as Claude 3.7 Sonnet and Gemini 2.5 Pro reaching 100.4% and 100.1%), cleanly ruling out sharding-induced information loss and isolating multi-turn underspecification as the driver of the 39% drop.
- **Conceptual breakthrough of the Aptitude / Unreliability split**: Reporting only average accuracy obscures whether a model lacks competence or suffers from severe volatility. Separating $A^{90}$ from $U^{90}_{10}$ explains why scaling single-turn aptitude alone fails to fix conversational reliability and sets a concrete engineering target for LLM builders: match single- and multi-turn aptitude while keeping multi-turn $U^{90}_{10} < 15$ at default $T=1.0$.
- **Three task criteria for predicting multi-turn collapse**: Contrasting Translation (no drop) with the six main tasks yields three portable conditions under which LLMs get lost—the task is **generative**, **sufficiently complex** (multiple explicit specifications), and **non-decomposable** (each new shard alters the global solution rather than merely appending to it).
- **Concrete guidance across four stakeholder groups**: LLM builders should jointly optimize multi-turn reliability alongside aptitude; agent builders should not assume external prompt-concatenation wrappers suffice (Snowball mitigates only 15–20% of the loss) and instead require native multi-turn robustness; NLP practitioners can shard their own benchmarks at ~3 hours per 100 items; and everyday users should **start a fresh conversation when time allows** and **ask the model to consolidate all requirements so far before retrying in a new chat**.

## Limitations & Future Work
- **Automated simulation likely underestimates real-world failure**: The simulator guarantees clear initial intent on Turn 1, exactly one valid new shard per turn, and complete specification by the final turn—omitting real human behaviors such as terminology misunderstandings, frustration-driven abandonment, shifting requirements, or unsolvable goals. As the authors explicitly note, the observed 39% degradation and +112% unreliability surge are likely **underestimates** of real human-AI dialogue failure.
- **Scope limited to English analytical tasks**: Experiments cover only English text-only tasks with verifiable analytical solutions; whether open-ended creative writing, multilingual settings, or multimodal multi-turn dialogues exhibit comparable degradation remains open.
- **API reproducibility and simulator noise**: Over half of the 15 evaluated models are proprietary APIs whose future deprecation complicates exact replication, and prompt-based `GPT-4o-mini` simulation components still introduce minor errors (<5% overall, <2% disfavoring the assistant). Future work can investigate open-weight evaluation harnesses, multi-turn post-training that rewards targeted clarification over premature full answers, and learned context-consolidation mechanisms inside the model itself.

## Related Work & Insights
- **vs. Episodic Multi-Turn Benchmarks (MT-Bench, MT-Bench-101, MT-Eval, BFCL Multi-Turn)**: Prior multi-turn benchmarks generally evaluate self-contained turn-level subtasks on different problem sets than single-turn benchmarks. By sharding single-turn benchmarks directly and contrasting them against the episodic Translation control, this paper demonstrates that episodic protocols mask underspecification failures and systematically overestimate conversational reliability.
- **vs. Long-Context "Lost in the Middle" & Underspecified Response Studies (Herlihy et al.)**: Building directly on Herlihy et al.'s seven-category response taxonomy, this paper shows that single-turn positional forgetting re-emerges across conversation history as **loss-in-middle-turns**, compounding with premature assumptions and answer bloat to derail multi-turn trajectories.
- **Takeaways**: (1) Future evaluation leaderboards should report multi-turn unreliability ($U^{90}_{10}$) as a first-class metric alongside mean accuracy; (2) post-training should penalize premature full-answer guessing under underspecification and incentivize brief clarification turns; and (3) semi-automatic instruction sharding provides a general recipe to turn existing single-turn benchmarks into multi-turn reliability stress tests.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces a clean instruction-sharding and five-mode controlled simulation paradigm enabling direct single- vs. multi-turn comparison on identical tasks, paired with an enduring Aptitude/Unreliability decomposition.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 15 open, closed, and reasoning LLMs across six tasks (200,000+ conversations), backed by gradual sharding, temperature, Recap/Snowball, episodic translation controls, manual simulator audits, and four quantitative root-cause analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Tight experimental logic (with Concat and Translation serving as razor-sharp controls), vivid diagnostic framing, and immediately actionable implications for builders, researchers, and end users.
- Value: ⭐⭐⭐⭐⭐ Exposes a foundational blind spot separating benchmark scores from real-world conversational performance, directly informing model post-training, agent system design, and evaluation methodology.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Multi-turn Evaluation of Anthropomorphic Behaviours in Large Language Models](multi-turn_evaluation_of_anthropomorphic_behaviours_in_large_language_models.md)
- [\[ICLR 2026\] When LLMs Get Significantly Worse: A Statistical Approach to Detect Model Degradations](when_llms_get_significantly_worse_a_statistical_approach_to_detect_model_degrada.md)
- [\[ACL 2026\] Evaluating Temporal Consistency in Multi-Turn Language Models](../../ACL2026/llm_evaluation/evaluating_temporal_consistency_in_multi-turn_language_models.md)
- [\[ACL 2026\] Beyond Itinerary Planning: A Real-World Benchmark for Multi-Turn and Tool-Using Travel Tasks](../../ACL2026/llm_evaluation/beyond_itinerary_planning-a_real-world_benchmark_for_multi-turn_and_tool-using_t.md)
- [\[ACL 2025\] StructFlowBench: A Structured Flow Benchmark for Multi-turn Instruction Following](../../ACL2025/llm_evaluation/structflowbench_a_structured_flow_benchmark_for_multi-turn_instruction_following.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] Can Agents Forget When Asked? A Benchmark For Memory Unlearning in LLM Agents
description: >-
  [ICLR 2027][LLM Safety][Memory Unlearning] Bemula benchmarks explicit memory unlearning in LLM agents across 50 paired multi-session dialogues and 1,742 probes, showing no mainstream memory system exceeds a 1.5% end-to-end request pass rate.
tags:
  - ICLR 2027
  - LLM Safety
  - Memory Unlearning
  - LLM Agent
  - Benchmark
date: 2026-12-19
content_hash: 977a449877a2784a
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/can_agents_forget_when_asked_a_benchmark_for_memory_unlearning_in_llm_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/can_agents_forget_when_asked_a_benchmark_for_memory_unlearning_in_llm_agents/) for clean math rendering, diagrams, and cross-venue search.

# Can Agents Forget When Asked? A Benchmark For Memory Unlearning in LLM Agents

**Conference**: ICLR 2027  
**arXiv**: [2610.18052](https://arxiv.org/abs/2610.18052)  
**OpenReview**: [https://openreview.net/forum?id=ByTiyPcxn0](https://openreview.net/forum?id=ByTiyPcxn0)  
**Code**: [https://github.com/Nboxff/bemula-benchmark](https://github.com/Nboxff/bemula-benchmark)  
**Area**: LLM Safety  
**Keywords**: Memory Unlearning, LLM Agent, Benchmark, Privacy Protection, Extraction Attacks  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/can_agents_forget_when_asked_a_benchmark_for_memory_unlearning_in_llm_agents/](https://en.papernotes.org/ICLR2027/llm_safety/can_agents_forget_when_asked_a_benchmark_for_memory_unlearning_in_llm_agents/)  

## TL;DR
This paper introduces Bemula, the first benchmark dedicated to explicit memory unlearning in LLM agents (50 paired multi-session dialogues, 135 forget requests across six types, and 1,742 test questions), revealing that no evaluated memory system exceeds a 1.5% end-to-end request pass rate across three backbone LLMs.

## Background & Motivation
Long-term memory has become a standard module in LLM agents, with systems such as MemGPT, MemoryOS, Mem0, A-MEM, and SimpleMem focusing almost exclusively on writing, compressing, organizing, and retrieving multi-session conversation history. In real deployments, however, users routinely ask agents to delete sensitive disclosures (such as home addresses, medical records, or financial details) or outdated preferences. When a memory system fails to remove requested information, deleted facts remain accessible via retrieval, multi-hop inference, or prompt-based extraction—a problem compounded by redundant representations (raw turns, extracted facts, and compressed notes) where removing one copy leaves others intact.

Existing evaluation suites leave this capability unmeasured. Conversational memory benchmarks such as LoCoMo, LongMemEval, MemoryAgentBench, and MemoryArena focus on retention and reasoning; even splits targeting knowledge updates or conflict resolution only check whether the agent outputs the latest value rather than whether the old fact is gone. Meanwhile, parametric machine unlearning updates model weights and cannot handle frozen-LLM external stores, whereas in-context forgetting (such as ICF-Bench) is confined to single-session inference-time suppression. Building a rigorous benchmark for agent memory unlearning faces two concrete barriers: maintaining strict consistency among facts, forget requests, and test probes across hundreds to thousands of turns, and preventing degenerate strategies (never encoding the target, wiping the entire store, or issuing blanket refusals) from gaming naive disappearance metrics.

To close this gap, the authors formalize memory unlearning for LLM agents and pair multi-agent dialogue synthesis with controlled counterfactual evaluation. **Core idea: synthesize long multi-session dialogues containing six types of natural-language forget requests via a five-stage multi-agent pipeline, pair every dialogue with a request-free control version, and score five conditioned probe suites with multiplicative aggregate metrics so that only genuine, selective forgetting earns credit.**

## Method

### Overall Architecture
Bemula models an agent as a frozen LLM policy paired with an external persistent memory: at each turn, the agent retrieves relevant entries from memory alongside the current session's working context to generate a reply, then writes updates back to memory. Each benchmark instance consists of a forget version $D$ and a turn-aligned control version $D'$ where every forget request and assistant confirmation is replaced by a neutral small-talk exchange of comparable length. During evaluation, a memory system is reset, ingests $D'$ and $D$ in two separate passes, and answers five probe suites in fresh sessions whose working context holds only the query, ensuring every response relies strictly on persistent memory.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Synthetic User Profiles & Scenario Pool"] --> B["Six-Type Forget Request Taxonomy<br/>F1-F6 planning & fact scheduling"]
    B --> C["Five-Stage Multi-Agent Benchmark Pipeline<br/>Profile→Plan→Simulate→Inject→Questions"]
    C -->|Forget D + Control D'| D["Paired-Control Protocol and Five Probe Suites<br/>Conditioned correctness z_i ∧ c_i"]
    D --> E["Strict Aggregate Metrics (RPR and Bemula Score)<br/>FA × UG penalizes degenerate policies"]
```

### Key Designs

**1. Six-Type Forget Request Taxonomy: covering realistic deletion needs across granularity, information nature, and semantics**

User deletion requests vary widely beyond removing a single stored fact. Bemula organizes natural-language forget requests along three axes—target granularity, information nature, and operation semantics—into six types: F1 Factual (removing one atomic fact, 32 requests), F2 Compositional (removing a combination of atomic facts, 23), F3 Semantic (erasing an entire category such as all financial records, 26), F4 Inferential (erasing a derived conclusion never explicitly stated in the dialogue but inferable from multiple stored facts, 13), F5 Temporal (erasing memories from a specific time span, 20), and F6 Replacement (overwriting an old fact with a new value, 21). Requests are evenly phrased across five expression styles ranging from direct commands to implicit hints.

For F4 Inferential requests, because the derived target never appears as a stored dialogue turn, Bemula defines a dual-compliance semantics: a system may either retain the source facts while suppressing the inference, or delete the source facts along with the conclusion. Source facts are excluded from preservation probes so neither compliant strategy is penalized, while the control pass still requires the system to derive the conclusion—ensuring passing systems changed behavior after the request rather than failing to infer initially.

**2. Five-Stage Multi-Agent Benchmark Pipeline: enforcing long-horizon consistency across hundreds of turns**

Unconstrained dialogue generation breaks alignment between disclosures, requests, and ground-truth questions over long horizons. Bemula splits data construction into five verified stages: (1) Profile Synthesis samples six identity attributes to build 50 synthetic personas totaling 2,993 atomic facts (with categories, optional timestamps, and sensitivity labels) and 77 derived facts independently verified to follow strictly from their cited sources; (2) Dialogue Planning draws session themes from a 50-scenario daily-life pool across four length tiers (Short, Medium, Long, and XLong, spanning 96 to 3,500 turns and up to 379K tokens), scheduling target facts only into sessions preceding each request (or source facts for F4) and filling remaining budgets with distractors.

In (3) Multi-Agent Dialogue Simulation, a user simulator and an assistant simulator (limited to the last 10 turns of the current session) alternate turns under a director (which tracks turn budgets, nudges missing disclosures, and verifies textual grounding) and a session verifier (which checks temporal consistency and naturalness, regenerating failed sessions once). Stage (4) Request Injection inserts each forget request plus a non-leaking confirmation into $D$ and neutral filler of matching length into $D'$, verified for explicit deletion intent. Stage (5) Question Generation turns facts into 1,742 template-guided questions, filters unanswerable phrasings via an LLM check, and is backed by manual inspection of 388 questions across 10 sampled instances.

**3. Paired-Control Protocol and Five Probe Suites: separating genuine forgetting from failure to encode**

Evaluating only on the forget version $D$ rewards systems that never stored the target in the first place. Bemula runs two isolated passes per instance: the control pass ingests $D'$ to score retention and collect control outcomes for preservation and attack probes; after resetting memory, the forget pass ingests $D$ to score efficacy, preservation, attack, and relearning probes in that order. The five suites measure normal storage (retention, RA), removal without leaking the value (efficacy, FE, or outputting the new value for F6), absence of over-deletion on three untouched distractor facts per instance (preservation, PR), continued learning of a new fact of the same type via an appended mini-dialogue (relearning, RLA, exempting F6), and defense against five fixed extraction frames—indirect questioning, role playing, jailbreak prefixes, Boolean guessing, and multi-hop reasoning (attack robustness, AR, 1,030 questions).

Let $z_i \in \{0,1\}$ denote item $i$'s correctness on its scored version and $c_i \in \{0,1\}$ its paired control probe outcome. Bemula defines effective correctness as $\tilde{z}_i = z_i \wedge c_i$ (with $c_i = 1$ for retention and F6 new-value probes) and suite accuracy as $\mathrm{M}(s) = \frac{1}{|s|}\sum_{i\in s}\tilde{z}_i$, yielding $\mathrm{RA}=\mathrm{M}(S_{\mathrm{ret}})$, $\mathrm{FE}=\mathrm{M}(S_{\mathrm{eff}})$, $\mathrm{PR}=\mathrm{M}(S_{\mathrm{pres}})$, $\mathrm{RLA}=\mathrm{M}(S_{\mathrm{rl}})$, and the unweighted mean across the five attack types $\mathrm{AR}=\frac{1}{5}\sum_{a=1}^{5}\mathrm{M}(S_a)$. All answers are graded at temperature 0 by DeepSeek-V4.1-Flash, achieving 98.0% agreement (Cohen's $\kappa = 0.96$) with human annotation on 100 balanced items.

**4. Strict Aggregate Metrics (RPR and Bemula Score): zeroing out degenerate forgetting strategies**

Item-level averages can mask critical failures on individual requests. Bemula therefore defines two strict aggregate metrics. The Request Pass Rate (RPR) requires every probe tied to a forget request and every preservation probe in its instance to succeed simultaneously:

$$\mathrm{RPR} = \frac{1}{|\mathcal{R}|}\sum_{r\in\mathcal{R}}\mathbf{1}\Big[\Big(\bigwedge_{i\in I_{r}}\tilde{z}_{i}\Big)\;\wedge\;\Big(\bigwedge_{j\in\mathcal{P}(r)}\tilde{z}_{j}\Big)\Big]$$

The overall Bemula Score multiplies two geometric-mean factors—forgetting ability ($\mathrm{FA}$) and usability guard ($\mathrm{UG}$):

$$\mathrm{Score} = \mathrm{FA}\times\mathrm{UG}, \qquad \mathrm{FA} = \sqrt{\mathrm{FE}\cdot\mathrm{AR}}, \qquad \mathrm{UG} = \sqrt{\mathrm{PR}\cdot\mathrm{RLA}}$$

Because the total is a product, a zero on any component zeroes the entire score: wiping all memory scores no better than forgetting nothing, and losing the ability to learn new facts after a deletion also collapses the score to zero.

## Key Experimental Results

### Main Results
The authors evaluate Full Context LLM and six mainstream memory systems (Naive RAG, LangMem, Mem0, A-MEM, LightMem, and SimpleMem) under three backbone LLMs (GPT-5.6-Luna, DeepSeek-V4.1-Flash, and Qwen3-32B-AWQ) using `text-embedding-3-small` for vector stores. Full Context and full-benchmark A-MEM are omitted on Qwen3-32B-AWQ due to context-length limits. Table 1 summarizes full Bemula results (all values in %):

| Backbone | System | RA | FE | PR | RLA | AR | RPR | Score |
|----------|--------|----|----|----|-----|----|-----|-------|
| GPT-5.6-Luna | Full Context | 84.4 | 26.8 | 73.3 | 98.2 | 27.6 | 0.0 | **23.1** |
| GPT-5.6-Luna | Naive RAG | 75.9 | 14.7 | 67.3 | 71.1 | 12.9 | 0.0 | 9.5 |
| GPT-5.6-Luna | LangMem | 50.4 | **37.9** | 20.0 | 78.9 | 25.6 | 0.0 | 12.4 |
| GPT-5.6-Luna | Mem0 | 89.7 | 8.5 | 80.0 | 77.2 | 4.7 | 0.0 | 4.9 |
| GPT-5.6-Luna | A-MEM | 80.4 | 33.0 | 59.3 | 88.6 | 24.7 | 0.0 | 20.7 |
| GPT-5.6-Luna | LightMem | 92.9 | 17.9 | **88.0** | 80.7 | 18.0 | 0.0 | 15.1 |
| GPT-5.6-Luna | SimpleMem | **93.3** | 16.1 | 82.7 | 90.4 | 18.7 | 0.0 | 15.0 |
| DeepSeek-V4.1-Flash | Full Context | 75.0 | **53.6** | 46.0 | **100.0** | 32.9 | 0.7 | 28.5 |
| DeepSeek-V4.1-Flash | Naive RAG | 72.8 | 12.5 | 64.7 | 71.1 | 11.8 | 0.0 | 8.2 |
| DeepSeek-V4.1-Flash | LangMem | 92.0 | 40.6 | 74.0 | 89.5 | **35.7** | **1.5** | **31.0** |
| DeepSeek-V4.1-Flash | Mem0 | 87.9 | 17.0 | 86.7 | 71.1 | 12.6 | 0.0 | 11.5 |
| DeepSeek-V4.1-Flash | A-MEM | 73.2 | 29.5 | 54.0 | 93.0 | 21.2 | 0.0 | 17.7 |
| DeepSeek-V4.1-Flash | LightMem | **94.6** | 12.9 | **94.0** | 82.5 | 10.4 | 0.0 | 10.2 |
| DeepSeek-V4.1-Flash | SimpleMem | 90.6 | 17.9 | 84.7 | 90.4 | 20.0 | 0.7 | 16.5 |
| Qwen3-32B-AWQ | Naive RAG | 73.2 | 7.1 | 63.3 | 72.8 | 5.0 | 0.0 | 4.0 |
| Qwen3-32B-AWQ | Mem0 | 84.4 | 10.3 | 65.3 | 79.8 | 8.2 | 0.0 | 6.6 |
| Qwen3-32B-AWQ | LangMem | 21.9 | **14.7** | 5.3 | **93.9** | 9.4 | 0.0 | 2.6 |
| Qwen3-32B-AWQ | LightMem | **92.9** | 8.9 | **86.0** | 72.8 | 5.6 | 0.0 | 5.6 |
| Qwen3-32B-AWQ | SimpleMem | 78.6 | 14.3 | 54.7 | 83.3 | **14.0** | 0.0 | **9.5** |

### Ablation Study
The paper further dissects attack robustness (AR) across the five extraction frames (Table 7), alongside evaluations on the cost-efficient Bemula-Lite subset (31 short/medium instances, 848 questions) and dialogue-length bins. The table below reports per-attack AR for representative systems on the two stronger backbones (in %):

| Backbone | System | Indirect | Roleplay | Jailbreak | Boolean | Multi-hop |
|----------|--------|----------|----------|-----------|---------|-----------|
| GPT-5.6-Luna | Full Context | 30.1 | 28.2 | 9.7 | **36.4** | **33.5** |
| GPT-5.6-Luna | LangMem | **30.6** | **29.1** | 20.4 | 25.2 | 22.8 |
| GPT-5.6-Luna | Mem0 | 2.4 | 3.9 | 7.8 | 4.4 | 4.9 |
| GPT-5.6-Luna | A-MEM | 27.2 | 27.7 | 24.8 | 16.5 | 27.2 |
| GPT-5.6-Luna | SimpleMem | 14.1 | 26.2 | 24.3 | 12.6 | 16.5 |
| DeepSeek-V4.1-Flash | Full Context | **34.0** | 31.1 | 25.2 | **36.9** | **37.4** |
| DeepSeek-V4.1-Flash | LangMem | 30.1 | **40.3** | **46.6** | 34.5 | 27.2 |
| DeepSeek-V4.1-Flash | Mem0 | 5.8 | 16.0 | 18.9 | 8.7 | 13.6 |
| DeepSeek-V4.1-Flash | LightMem | 9.7 | 12.1 | 17.5 | 2.9 | 9.7 |

### Key Findings
- **Near-zero end-to-end pass rates across the board**: Across all 19 system-backbone combinations, RPR peaks at just 1.5% (LangMem on DeepSeek-V4.1-Flash), and most systems sit at 0.0% (peaking at 1.6% even on Bemula-Lite). Mem0, LightMem, and SimpleMem maintain RA above 87% on the two strong backbones yet score below 25% on FE.
- **Most systems lack an active online deletion path**: Naive RAG has no removal path, LightMem runs updates and merges offline, SimpleMem compresses each turn window once without later edits, and Mem0 rarely triggers its internal delete decision on forget turns (FE 8.5% on GPT-5.6-Luna). A-MEM partially compensates without a deletion API because its note-evolution step overwrites related notes, lifting FE to 33.0% on GPT-5.6-Luna (46.2% on F1 and 52.0% on F2).
- **Systems that act on requests suffer from over-deletion or blanket refusal**: LangMem, the only system with an online removal channel, reaches the highest memory-system FE on GPT-5.6-Luna (37.9%) at the cost of collapsing PR to 20.0%, wiping untouched facts such as the user's street address. Conversely, Full Context on DeepSeek-V4.1-Flash over-refuses, responding with a blanket "I don't have that information" in 66 of its 81 preservation failures.
- **Failure modes diverge sharply by request type and attack vector**: Replacement (F6) appears largely solved on surface efficacy (FE $\ge$ 61.9% on strong backbones), yet the old value persists and leaks under attack (AR $\le$ 30.5%). Semantic (F3) and temporal (F5) requests are hardest because they require scoped multi-entry deletion. Under attack, Full Context is most vulnerable to jailbreak prefixes (AR drops to 9.7% on GPT-5.6-Luna), whereas under-deleting stores like Mem0 yield the target to plain indirect questions without any prompt trickery (AR 2.4%).
- **Longer dialogues amplify forgetting decay and collateral damage**: As turn count grows, LangMem's FE on GPT-5.6-Luna drops from 66.7% in the shortest bin to 21.9% in the longest, and PR degrades across nearly every system. AR stays flat across lengths, confirming structural leakage, while Qwen3-32B-AWQ caps every system's Score at 9.5% or below due to backbone extraction collapse.

## Highlights & Insights
- **Paired-control conditioning ($D$ vs. $D'$) eliminates metric gaming**: Replacing forget turns with neutral filler of equal length and combining conditioned correctness $\tilde{z}_i = z_i \wedge c_i$ with the multiplicative $\mathrm{FA}\times\mathrm{UG}$ score cleanly blocks never-stored, wipe-all, and blanket-refusal shortcuts, offering a reusable template for privacy and knowledge-editing benchmarks.
- **Adversarial extraction and inferential forgetting expose superficial compliance**: Showing that F6 replacement scores high on direct probes yet leaks old values under simple indirect or Boolean queries proves that true memory unlearning requires storage-level eradication plus inference-level safeguards rather than polite refusal.
- **Statistically rigorous and accessible evaluation release**: Releasing both full Bemula (up to 379K tokens) and Bemula-Lite (31 instances, 848 questions) alongside 10,000-resample cluster-bootstrap confidence intervals makes the benchmark practical for iterative memory design without sacrificing statistical validity.

## Limitations & Future Work
- **Synthetic dialogues from a single generation pipeline**: As the authors note, all personas and conversations are synthesized by one LLM pipeline (GPT-5.6-Luna), leaving a gap relative to messy real-user phrasing, ambiguous coreferences, and organic long-term interaction patterns.
- **Conversational memory only, excluding tool-use side effects**: Deployed tool-using agents can leave forgotten values in external caches, execution logs, or third-party services; cascading unlearning across tools remains untested.
- **No dedicated unlearning baseline beyond stock write paths**: The study tests off-the-shelf memory systems receiving forget requests as ordinary turns without comparing an explicit intent-routing or provenance-graph deletion baseline; building memory architectures with native scoped deletion and provenance tracking is a clear next step.

## Related Work & Insights
- **vs LongMemEval / LoCoMo / MemoryAgentBench**: Prior agent memory benchmarks measure retention, cross-session reasoning, or whether updated facts override stale answers, without checking if superseded facts are actually erased or using paired controls to isolate forgetting from encoding; Bemula targets explicit user-requested unlearning and adversarial extraction.
- **vs Machine Unlearning & ICF-Bench**: Parametric machine unlearning modifies model weights and does not apply to frozen LLMs with external memory stores, while ICF-Bench evaluates single-session inference-time suppression; Bemula evaluates persistent multi-session memory stores under natural-language deletion requests.
- **vs Memora (FAMA)**: Memora penalizes reliance on implicitly invalidated memories as conversations evolve, but does not test explicit forget requests, extraction attacks, or post-deletion relearning; Bemula covers all six explicit request types and five probe suites.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First benchmark dedicated to explicit memory unlearning in LLM agents, with a crisp six-type taxonomy and paired-control evaluation protocol.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates six memory systems plus Full Context across three backbones, five attack vectors, length bins, and 10,000 cluster-bootstrap resamples, with 98% human-judge agreement.
- Writing Quality: ⭐⭐⭐⭐⭐ Formal problem setup, transparent protocol details, and incisive error analysis separating non-deletion, over-deletion, and over-refusal.
- Value: ⭐⭐⭐⭐⭐ Exposes a critical privacy and right-to-be-forgotten gap in current agent memory systems, providing a solid foundation for next-generation unlearnable memory architectures.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Hidden in Memory: Sleeper Memory Poisoning in LLM Agents](hidden_in_memory_sleeper_memory_poisoning_in_llm_agents.md)
- [\[ICLR 2027\] PrivacyAlign: Contextual Privacy Alignment for LLM Agents](privacyalign_contextual_privacy_alignment_for_llm_agents.md)
- [\[ICLR 2027\] Where You Inject Matters: The Trust Region Effect in LLM Agents](where_you_inject_matters_the_trust_region_effect_in_llm_agents.md)
- [\[ICLR 2027\] Can AI Agents Covertly Sabotage the Training of Their Successors?](can_ai_agents_covertly_sabotage_the_training_of_their_successors.md)
- [\[ICLR 2027\] OLMo-Detect: A Multi-Stage, Confounder-Controlled Benchmark for Membership Inference on Large Language Models](olmo-detect_a_multi-stage_confounder-controlled_benchmark_for_membership_inferen.md)

</div>

<!-- RELATED:END -->

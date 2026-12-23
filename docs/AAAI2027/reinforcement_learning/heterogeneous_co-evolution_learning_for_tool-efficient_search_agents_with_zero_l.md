---
title: >-
  [Paper Note] Heterogeneous Co-Evolution Learning for Tool-Efficient Search Agents with Zero Labels
description: >-
  [AAAI 2027][Reinforcement Learning][Tool Use] ZEST-Search trains search agents on evidence-grounded questions generated online, improving macro exact match across seven QA benchmarks while using fewer queries in most configurations.
tags:
  - AAAI 2027
  - Reinforcement Learning
  - Tool Use
  - Verifiable Rewards
  - Multi-hop Question Answering
content_hash: 16a91973685cfe38
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/reinforcement_learning/heterogeneous_co-evolution_learning_for_tool-efficient_search_agents_with_zero_l/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/reinforcement_learning/heterogeneous_co-evolution_learning_for_tool-efficient_search_agents_with_zero_l/) for clean math rendering, diagrams, and cross-venue search.

# Heterogeneous Co-Evolution Learning for Tool-Efficient Search Agents with Zero Labels

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2610.39682](https://arxiv.org/abs/2610.39682)  
**Code**: [https://github.com/qinwenluo/ZestSearch](https://github.com/qinwenluo/ZestSearch)  
**Area**: Reinforcement Learning  
**Keywords**: verifiable rewards, heterogeneous co-evolution, multi-hop question answering, tool use  
**Web**: [https://en.papernotes.org/AAAI2027/reinforcement_learning/heterogeneous_co-evolution_learning_for_tool-efficient_search_agents_with_zero_l/](https://en.papernotes.org/AAAI2027/reinforcement_learning/heterogeneous_co-evolution_learning_for_tool-efficient_search_agents_with_zero_l/)  

## TL;DR

ZEST-Search generates evidence-grounded training tasks online from unlabeled questions and separately trains a proposer to choose what to ask and a solver to decide when to search. Each configuration improves macro exact match over its own initial checkpoint on seven QA benchmarks, and most use fewer queries on average.

## Background & Motivation

Retrieval-augmented generation (RAG) with a fixed retrieval step typically fetches documents before answering. A search agent must also decide when to query, what to query for, and when to stop. Methods such as Search-R1 use final-answer correctness to train that policy, but if two trajectories answer the same question correctly, correctness alone cannot tell which used two fewer searches. A fixed question set also stays the same as the solver improves: once formerly difficult questions are nearly always answered correctly, rollouts on those questions provide little contrast in correctness.

Generating questions online changes the training distribution, but the hardest questions are not necessarily the most useful. If all trajectories fail, the solver may lack the necessary capability, or the question may be ambiguous or keyed to a bad answer. Using the same model for both roles also ties online generation cost to solver size. The paper therefore focuses on two observable quantities: the fraction of the current solver's rollouts that answer a new question correctly and the number of valid queries made by each rollout on that question.

**Core Idea**: Find a retrievable target entity and supporting clues before writing the question, then train the proposer to favor questions with both successes and failures and the solver to search less when it can still answer correctly.

## Method

### Overall Architecture

Training starts with unlabeled reference questions. Answer-first generation picks targets, evidence-path question generation builds and filters QA pairs, and the solver performs grouped search. Asymmetric rewards update the two roles using correctness and query counts from the same rollout group. Validated questions can also reenter the reference buffer. At inference time, only the trained solver runs: it receives a new question, queries the corpus as needed, and returns a final answer. The proposer and reward calculation are not used.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Reference buffer"] --> B["Answer-first generation"]
    B --> C["Evidence-path<br/>question generation"]
    C -->|Statically validated questions| A
    C -->|Training QA pairs| D["Grouped search"]
    D -->|Correctness and query counts| E["Asymmetric rewards"]
    E -.->|Train proposer| B
    E -.->|Train solver| D
    F["Test question"] -->|Solver only| D
    D -->|Inference output| G["Final answer"]
```

### Key Designs

**1. Answer-first generation: borrow only the semantic type from the reference question**

The proposer does not answer the reference question. If the expected answer is an entity, it generates another searchable entity of that type. If the answer is a non-entity value such as a number or a time, the proposer takes a salient entity or related topic from the question as a type cue. This avoids treating a guessed reference answer as ground truth or sampling from a fixed answer pool. A program checks the output format, the entity, and its retrieval support before retaining it as the target answer for a new question (Eq. 6; Appendix C.2).

Retrieval support only means that the entity can be found in the corpus. Exact or approximate title matches or a short entity name found near the beginning of a passage can provide that support. This step neither links the entity to an external knowledge base nor checks whether a question generated later has that entity as its only answer.

**2. Evidence-path question generation: organize clues along entity relations**

Starting from the target, the system retrieves documents, splits them into sentences, and finds sentences where the current entity and another valid entity co-occur. The new entity seeds the next retrieval step. Each edge retains its source sentence and provenance and is ranked using cues such as lexical relations and title support. Paths are recorded from the outer clue toward the target and checked for their endpoint, continuity, repeated entities, and sentence support. Appendix C.3 also notes that documents containing the target are excluded after the seed retrieval to limit shortcuts, but shorter paths, answer-only grounding, and explicitly flagged uncertified fallbacks can be retained. Having generation context does not imply having a certified multi-hop path.

Given the target, path, and sources, the proposer writes a question that keeps the relational clues without naming the target. Static validation checks properties such as format, length, nonempty evidence, and direct appearances of normalized target aliases. No second large language model (LLM) acts as a judge. This filters clear failures before expensive solver sampling, but does not establish evidence entailment, answer uniqueness, or multi-hop necessity (Appendix C.4–C.5).

**3. Grouped search: measure both difficulty and cost on the same question**

The solver sees the new question, not the target or the path used to write it. During each trajectory it can keep reasoning, issue a query, or submit an answer. Retrieved passages inform later actions but are masked in the policy update because the policy did not generate those tokens. The rollout ends with a valid final answer or exhaustion of the search-turn budget. A program compares the final answer against the target using exact match. Only successfully parsed search actions count; malformed actions can stay in the trajectory text without incrementing the query count.

The fraction of successful independent rollouts measures difficulty for the current solver. The valid query counts distinguish the search costs of trajectories on that same task (Eqs. 5, 10–12). Grouping avoids using the query count on a simple question to penalize another question that requires more external evidence.

**4. Asymmetric rewards: within-group difficulty for the proposer, correctness-gated cost for the solver**

The proposer earns the highest reward for a valid question when its pass rate is near the middle. All-correct and all-wrong groups earn zero, and invalid questions earn a fixed negative reward. The solver receives a nonzero reward only for a correct answer, with query cost normalized by one plus the largest query count on the same question. Searching less on a failed rollout therefore does not earn credit (Eqs. 13–15). This is not a zero-sum game: the same useful question can earn a positive proposer reward and yield several highly rewarded solver trajectories.

### A Worked Example

Figure 1 begins with a reference question about the author of *Gone with the Wind*. Rather than answering it, the proposer selects Roald Dahl as the new target. Retrieval first connects Roald Dahl to *James and the Giant Peach*, then links the book to its character Aunt Sponge. The generated question reverses that direction, asking for the author of the book in which Aunt Sponge appears.

The figure shows Andy Stanton and Roald Dahl as candidate rollout answers. The former does not match the target; the latter does. Other correct trajectories in the same group could then be distinguished by how many queries they used. The pictured candidates do not constitute a full rollout group, so the actual group accuracy cannot be inferred from them.

### Loss & Training

Let $p$ be the exact-match fraction in a group, $c_k$ the binary correctness indicator for trajectory $k$, and $n_k$ its valid query count. In common notation, Eqs. 13–15 become:

$$
R_{\mathrm{proposer}} = 4p(1-p), \qquad
R_{\mathrm{solver},k} = c_k\left(1-\lambda\frac{n_k}{1+\max_{1\le j\le K}n_j}\right).
$$

The default group size is $K=5$, so the observed reward peaks at $2/5$ or $3/5$ correct, not exactly one half. Each trajectory allows up to three search turns with three passages per query. Appendix A lists an invalid-task reward of $-1.0$, a tool penalty coefficient of $\lambda=0.1$, and a 20-step warm-up. The proposer uses REINFORCE++ with task-level rewards; the solver uses Group Relative Policy Optimization (GRPO) over tool-interleaved trajectories, standardizing rewards within each question group. The two policies are updated separately and may use checkpoints that differ in size, model family, or instruction tuning.

## Key Experimental Results

### Main Results

Selected before-and-after comparisons from Table 1. EM is normalized exact match, macro-averaged equally across NQ, TriviaQA, PopQA, HotpotQA, 2Wiki, MuSiQue, and Bamboogle. Queries counts successfully parsed search actions per example on average; it does not measure latency or token cost.

| Proposer / Solver | Macro EM (%), initial → trained | Queries, initial → trained |
|---|---:|---:|
| Qwen2.5-3B-Instruct / Qwen2.5-3B-Base | 13.4 → 27.9 | 0.85 → 1.01 |
| Qwen2.5-7B-Instruct / Qwen2.5-7B-Base | 21.8 → 38.2 | 1.59 → 1.16 |
| Qwen3-4B / Qwen2.5-7B-Base | 21.8 → 36.9 | 1.59 → 1.08 |
| LLaMA3-8B-Instruct / Qwen2.5-7B-Base | 21.8 → 39.5 | 1.59 → 1.54 |
| Qwen2.5-7B-Instruct / Search-R1 | 25.2 → 30.3 | 2.26 → 1.58 |
| Qwen2.5-7B-Instruct / ZeroSearch | 31.8 → 35.7 | 1.12 → 1.09 |

With Qwen2.5-7B-Instruct as proposer and Qwen2.5-7B-Base as solver, macro EM across the seven benchmarks rises from 21.8% to 38.2%, and mean queries fall from 1.59 to 1.16. The initial checkpoint is evaluated by averaging EM across eight sampled responses per question, while the trained checkpoint generates one greedy response per question. Both allow up to three search turns, but the different decoding protocols prevent attributing the entire difference to training.

### Ablation Study

Table 2 measures mixed groups as the share of valid questions with both correct and incorrect rollouts. The monotonic reward favors questions the solver never gets right. The intermediate-difficulty reward yields more mixed groups and higher macro EM, but also more queries in this comparison.

| Proposer reward | Mixed (%) | All wrong (%) | All correct (%) | Macro EM (%) | Queries |
|---|---:|---:|---:|---:|---:|
| Intermediate difficulty $4p(1-p)$ | 21.63 | 43.80 | 34.57 | 37.59 | 1.23 |
| Monotonic difficulty $1-p$ | 12.81 | 83.95 | 3.24 | 35.77 | 1.10 |

Table 3 compares generation conditioned directly on documents containing the answer with evidence-path-guided generation (EPG). The hop percentages in the last two columns are conditional on mixed groups, not percentages of all generated questions.

| Config | Answer leakage (%) | Mixed groups (%) | Two-hop share (%) | Three-hop share (%) |
|---|---:|---:|---:|---:|
| Direct answer-document retrieval | 9.6 | 29.2 | 4.8 | 0.00 |
| EPG | 21.2 | 27.6 | 26.1 | 2.2 |
| EPG + RL | 2.0 | 42.4 | 37.7 | 7.6 |

### Key Findings

- Explicit paths do not automatically improve question quality. EPG without reinforcement learning (RL) raises both the multi-hop share and answer leakage; only after joint training does leakage drop below the direct answer-document retrieval control.
- In the 400-step comparison in Figure 2(c), $\lambda=0$ yields 37.88% EM and 1.43 queries, while $\lambda=0.1$ yields 37.59% and 1.23 queries. This curve measures the cost–accuracy trade-off and should not be pooled with the Table 1 main results.
- Appendix Table 5 increases both the target-path budget and the solver's search-turn limit to 4. Compared with the default configuration, macro EM rises from 38.2% to 39.3%, and queries rise from 1.16 to 1.28. This change cannot be attributed to longer training evidence paths alone.

## Highlights & Insights

- Both rewards use the same trajectories but answer different questions: is this worth asking again, and which correct trajectory used fewer queries? Using correctness rather than the solver's discounted reward to estimate difficulty avoids treating query cost itself as failure.
- Putting inexpensive static checks before solver sampling suits QA corpora with identifiable entities and document sources. In Appendix Table 6, 302 of 500 candidates are accepted. Context is constructed for all 411 retrieval-supported targets, but that does not imply that all of them passed strict multi-hop path certification.

## Limitations & Future Work

- Zero-label does not mean data-free: the buffer uses question text from the NQ training split, evidence comes from Wikipedia, the system synthesizes training targets, and evaluation still uses benchmark answers. An entity-first approach and exact match should not be assumed to generalize to open-ended, numeric, or multiple-answer QA.
- Valid queries are easy to count, but the count does not establish whether each query helped or found the right evidence. Using the same decoding protocol to report accuracy, evidence use, latency, and token cost would better test whether redundant search actually decreased.
- Static checks cannot guarantee that the evidence uniquely supports the answer, and a path does not prove that multiple hops are necessary. Future work could report certified and fallback examples separately and remove intermediate evidence in a counterfactual control to test for shortcuts.

## Related Work & Insights

- **vs Search-R1**: Both use reinforcement learning to learn when to retrieve. ZEST-Search adds online question generation and a within-task query discount on correct trajectories. Starting from Search-R1 demonstrates continual training, not a head-to-head comparison under equal training budgets.
- **vs Dr. Zero**: Both use solver feedback for zero-label self-evolution. The reported results in Appendix B.4 use different models and search-turn limits, making the comparison indicative only. ZEST-Search differs by using independently parameterized proposer and solver policies and constructing textual evidence paths online.

## Rating

- Novelty: 4/5. Combines evidence-guided task generation, within-task difficulty feedback, and within-task tool cost in one training loop.
- Experimental Thoroughness: 4/5. Covers seven benchmarks and studies the main rewards, but the primary comparison does not match decoding protocols.
- Writing Quality: 4/5. The main text explains the training loop, and the appendix clarifies what static validation actually checks.
- Value: 4/5. The curriculum design is useful for entity-centric search QA; exact match and retrieval coverage determine where it applies.

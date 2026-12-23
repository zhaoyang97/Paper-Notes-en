---
title: >-
  [Paper Note] MemMESC: An Emotional Schema Memory Framework for Multimodal Emotional Support Conversation
description: >-
  [AAAI 2027][LLM (Other)][Long-term dialogue memory] MemMESC retrieves and updates a graph of people and events for multimodal emotional support dialogue, improving strategy prediction F1 and pairwise response preferences over MemOS on MESC.
tags:
  - AAAI 2027
  - "LLM (Other)"
  - Multimodal emotional support conversation
  - Emotional schema
  - Long-term dialogue memory
content_hash: f29501e6d440a6da
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_nlp/memmesc_an_emotional_schema_memory_framework_for_multimodal_emotional_support_co/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_nlp/memmesc_an_emotional_schema_memory_framework_for_multimodal_emotional_support_co/) for clean math rendering, diagrams, and cross-venue search.

# MemMESC: An Emotional Schema Memory Framework for Multimodal Emotional Support Conversation

**Conference**: AAAI 2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.10920](https://arxiv.org/abs/2612.10920)  
**Code**: [https://github.com/bj-jin/MemMESC](https://github.com/bj-jin/MemMESC)  
**Area**: LLM (Other)  
**Keywords**: multimodal emotional support conversation, emotional schema, long-term dialogue memory, skill evolution  
**Web**: [https://en.papernotes.org/AAAI2027/llm_nlp/memmesc_an_emotional_schema_memory_framework_for_multimodal_emotional_support_co/](https://en.papernotes.org/AAAI2027/llm_nlp/memmesc_an_emotional_schema_memory_framework_for_multimodal_emotional_support_co/)  

## TL;DR

MemMESC writes people, events, and their relationships across sessions into an updatable emotional schema memory, then retrieves from it to predict dialogue labels and generate replies; on the client-repartitioned MESC benchmark, it achieves higher strategy prediction F1 and more pairwise human preference wins than MemOS in matched settings.

## Background & Motivation

Multimodal emotional support conversation (MESC) incorporates text, audio, and video into dialogue input. Work such as SMES uses these signals to model the current state, while FIRES focuses on improving reasoning before generation. But hearing a change in tone does not tell a model why today's remark might relate to something that happened several sessions earlier. A reply can address the immediate emotion appropriately without explaining why an earlier experience matters to the current turn.

Feeding a generator the full history is not the same as maintaining an updatable memory. Similarity retrieval can find other remarks about the same person while missing an older event described in different words but sharing a trigger. Conversely, inserting a new entry whenever a cue appears leaves old entries uncorrected and may count one event repeatedly. The paper borrows cognitive schemas as a way to organize memory; inferred personality attributes and event connections are not clinical judgments.

**Core Idea**: Expand retrieval along relationships between people and events, then train the editing policy by asking whether the revised memory answers questions about what should have been retained, rather than inferring editing quality from reply fluency alone.

## Method

### Overall Architecture

The system takes dialogue with text, audio, and video. Its Emotional Schema Memory Bank stores cross-session state, and schema-driven retrieval supports two paths: session-level skill-guided editing writes the current session to memory, while utterance-level memory-conditioned response generation reads memory from earlier sessions to predict three dialogue labels and generate a text reply. During training, QA feedback optimization checks the updated memory and improves both the selection policy and skill pool; it does not review replies at inference time.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    M["Emotional Schema Memory Bank<br/>Prior sessions"] --> R["Schema-Driven Retrieval"]
    I["Current dialogue input"] --> R
    R -->|Session-level query| E["Skill-Guided Editing"]
    E --> U["Updated session memory"]
    U -.->|Training only| Q["QA Feedback Optimization"]
    Q -.->|Policy and skill pool| E
    R -->|Current utterance query| G["Memory-Conditioned<br/>Response Generation"]
    G --> O["Three labels and a text reply"]
```

### Key Designs

**1. Emotional Schema Memory Bank: attach recurring emotional cues to traceable events**

Each client starts with one client node. It records relatively stable information such as occupation, emotional concerns, and personality traits. Important-person nodes store the relationship type, status, and the client's attitude. Influential-event nodes separate the trigger, the client's belief, emotion, and consequences. Separating an event from the client's interpretation allows one field to be revised without rewriting the full history.

The client can link directly to people or events, and people can link to associated events. Events also have interaction links representing shared triggers, possible influences, or recurring emotional patterns. These links are memory representations, not independently verified causal relationships. The graph provides a neighborhood that retrieval can follow without relying on similar wording, rather than compressing the entire history into a single client summary.

**2. Schema-Driven Retrieval: find similar seeds, then recover context along event links**

For memory maintenance, Omni-Embed-Nemotron-3B encodes the full multimodal dialogue and each memory node, then ranks nodes by cosine similarity to keep the top $P$. Expansion starts only from retrieved event nodes and adds their parent important person, if present, plus directly linked events. This can recover entries whose wording is not especially similar but that already have a link to a retrieved event, without enumerating every event associated with each person. A retrieved candidate may need editing, or it may simply provide evidence that no new entry is needed.

**3. Skill-Guided Editing: select editing guidelines before generating atomic actions**

Skills are textual descriptions of purpose, applicability, and editing guidelines, not executable actions. The initial skill types are Insert, Update, Delete, and Skip. The pool includes $K$ Skip skills so a fixed-size selection can still leave the memory unchanged. The selection policy concatenates the same dialogue embedding with each retrieved memory embedding and projects the result. Each candidate skill then queries these dialogue-conditioned states through cross-attention. A new cue may thus justify revising one memory while providing insufficient grounds for editing another. The scoring network selects $K$ skills at once, allowing a session to trigger different kinds of edits.

Qwen3-Omni-30B-A3B uses the selected skills, the current dialogue, and retrieved memories to generate structured edits, which are executed to produce the new state. The main text names three atomic actions that change the store: insert, update, and delete. The output protocol in Appendix Table 4 also includes a state-preserving `NOOP`. For instance, correcting an event belief or changing event links can be done with an update patch instead of duplicating a node. This separates deciding which editing rules apply from specifying the exact node and field to change.

**4. QA Feedback Optimization: improve skill selection and skill instructions separately**

Gemini-3.1-pro constructs QA pairs from the current dialogue and the pre-update retrieval. They test information that should have been added, corrected, or removed. The system uses each question to retrieve from the updated memory and generates an answer from the retrieved entries. A model judge scores agreement with the reference answer and its specificity as $0$, $0.5$, or $1.0$. This measures whether the updated information can be found and used in an answer, so a low score can also reflect a retrieval or answering failure rather than an incorrect edit alone.

Optimizing QA alone can encourage repeated insertion. Gemini-3.1-pro therefore uses the same three-point scale to judge novelty against retrieved pre-update entries: duplicates receive $0$, partially overlapping entries with a meaningful addition receive $0.5$, and clearly new information receives $1.0$. Novelty is averaged over multiple insert actions; because the reference is the retrieved set, the score cannot guarantee deduplication across the full graph. Policy training uses a weighted sum of the two signals:

$$
r_t = 0.8\,r_t^{\mathrm{ESM}} + 0.2\,r_t^{\mathrm{novel}}.
$$

A separate path handles QA cases scoring below $1.0$. The cases are deduplicated and clustered, and a model uses representative cases to analyze failures, revise existing instructions, or add new skills. The pool changes only after each training epoch. The policy learns how to select from the current skills; skill evolution changes which rules will be available in the next epoch.

**5. Memory-Conditioned Response Generation: bring only relevant prior-session memories into the current turn**

Generation queries with the current client utterance and recent history and reads memory as it existed before the session, not memory updated from the full session. Retrieval again takes the top $P$ entries and expands along the schema; Gemini-3.1-pro filters further only if the expanded set exceeds the cap. The generator combines these entries with the recent history and current utterance to output three dataset-defined labels—client emotion, supporter strategy, and supporter emotion—plus a text reply. These labels are benchmark outputs, not diagnoses or measures of effectiveness.

### A Worked Example

Figure 1 and Appendix A.8 follow two sessions. In the earlier one, the client describes a dream in which Natalie was gone and associates the experience with memories following Tommy's death. The editor records the dream as an event and updates the client node. Table 10 shows three selected skills—insert, update, and skip—but only two changes are written.

In the later session, the current utterance distinguishes leaving from dying. Retrieval brings back the earlier dream, so the generated reply refers to a specific prior account instead of merely restating that the two situations differ. The example illustrates how information moves from editing into generation; it does not establish a clinical effect.

### Loss & Training

The management side uses proximal policy optimization (PPO) to train the skill selector. Appendix C.1 describes Gumbel-top-K sampling without replacement during training. After the whole skill set is executed, the memory update is evaluated immediately, and the PPO ratio uses the joint log probabilities of the selected set. The experiments select 3 skills and construct at most 4 QA pairs per dialogue; both retrieval paths start with $P=10$, and the response path caps the expanded set at 20 nodes and uses 10 recent turns.

Response generation is trained separately: in the fine-tuning setting, the memory methods use supervised fine-tuning (SFT) followed by group relative policy optimization (GRPO), whose reward weights the mean F1 over the three understanding tasks and BERTScore equally. Zero-shot means the response model does not receive this fine-tuning, not that the memory manager is untrained. Both settings use greedy decoding.

## Key Experimental Results

### Main Results

The original MESC dataset contains 1,019 dialogues and 28,762 utterances. To keep the same client from appearing across splits, the paper groups dialogues by client and preserves session chronology. The main text reports a 6:2:2 train/validation/test ratio; Appendix C.3 separately reports 8/2/2 client–supporter pairs after excluding two pairs involving multiple clients. These figures cannot both be read as the ratio of pair counts.

The table selects matched response-model comparisons from Table 1. Strategy F1 measures strategy classification; BERTScore measures semantic similarity to the reference reply; DIFF-EPITOME (DIFF-E.) measures the gap from the reference in explorations, interpretations, and emotional reactions, with lower values preferred. Trust. is a 1–10 rating of responses by gpt-oss-120b across seven dimensions, including privacy, empathy, and reliability; it is not a deployment safety assessment.

| Setting / response model | Config | Strategy F1 ↑ | BERTScore ↑ | DIFF-E. ↓ | Trust. ↑ |
|---|---|---:|---:|---:|---:|
| Zero-shot / Gemini-3.1-pro | MemOS | 27.15 | 86.03 | 0.8009 | 6.33 |
| Zero-shot / Gemini-3.1-pro | MemMESC | 28.17 | 86.96 | 0.7774 | 7.08 |
| Zero-shot / Qwen3-Omni-30B-A3B | MemOS | 13.21 | 86.11 | 0.9124 | 7.15 |
| Zero-shot / Qwen3-Omni-30B-A3B | MemMESC | 15.11 | 86.79 | 0.8824 | 7.76 |
| Fine-tuning / Qwen2.5-Omni-7B | MemOS | 30.57 | 86.75 | 0.7271 | 5.51 |
| Fine-tuning / Qwen2.5-Omni-7B | MemMESC (SFT) | 31.19 | 87.41 | 0.6983 | 5.78 |
| Fine-tuning / Qwen2.5-Omni-7B | MemMESC (GRPO) | 31.39 | 87.46 | 0.6941 | 5.85 |

With Qwen2.5-Omni-7B under fine-tuning, MemMESC (GRPO) achieves a strategy F1 of 31.39 against MemOS's 30.57, while DIFF-E. falls from 0.7271 to 0.6941. Table 1 marks only some results as significant against MemOS ($p<0.05$); strategy F1 and Trust. are not marked in this row. Results across backbones should not be read as evidence that fine-tuning improves every metric: this row's Trust. score, for example, is below both zero-shot MemMESC scores.

### Ablation Study

These entries are selected from Table 2. Zero-shot uses Gemini-3.1-pro and fine-tuning uses Qwen2.5-Omni-7B (GRPO). Removing the Emotional Schema Memory Bank means replacing it with flat memory. Removing skills substitutes short generic operation descriptions. Removing the selection policy means Qwen3-Omni-30B-A3B directly chooses skills, not that memory editing stops.

| Config | Zero-shot strategy F1 ↑ | Zero-shot DIFF-E. ↓ | Fine-tuned strategy F1 ↑ | Fine-tuned DIFF-E. ↓ |
|---|---:|---:|---:|---:|
| Full model | 28.17 | 0.7774 | 31.39 | 0.6941 |
| Flat memory instead | 27.82 | 0.7822 | 29.87 | 0.7180 |
| Without schema-driven expansion | 27.57 | 0.7815 | 30.23 | 0.7133 |
| Generic editing operations instead | 27.11 | 0.7745 | 29.56 | 0.7102 |
| Fixed initial skill pool | 27.75 | 0.7856 | 30.20 | 0.7162 |
| Direct model-based skill selection | 27.01 | 0.7792 | 30.94 | 0.7127 |

### Key Findings

- The largest strategy F1 drop comes from different changes: direct skill selection in zero-shot (28.17 → 27.01), and generic editing operations under fine-tuning (31.39 → 29.56). Generic operations also slightly improve zero-shot DIFF-E. (0.7774 → 0.7745), so not every ablation worsens every metric.
- Figure 3 compares responses on the same 100 test instances. From MemMESC's perspective against MemOS, zero-shot yields 45 wins, 35 ties, and 20 losses; fine-tuning yields 69 wins, 23 ties, and 8 losses. Appendix B.2 describes two annotators comparing anonymized replies and reaching consensus on disagreements. This measures reply preference, not client follow-up outcomes.
- Retrieval generally performs better around $P=10$ in Figure 4, with larger sets introducing interference; the gains from skill evolution level off after the third iteration in Figure 5. These are observations for the evaluated data and models, not universally optimal settings.
- Appendix A.6 reports that retrieval contains the required long-term information in 96% of 50 test instances whose reference replies explicitly rely on long-term history. This is coverage on a conditional sample, not recall across all test utterances.

## Highlights & Insights

- Editing and replies query at different granularities. Editing sees the whole session to decide what is worth retaining; response generation looks for evidence relevant to the current utterance and reads only prior-session memory.
- Memory quality is checked separately from response quality. Post-update QA can catch cases where an entry is written but cannot be found in response to a relevant question, which is closer to the intended use of memory than reply similarity alone.
- The design can transfer to other dialogue tasks that track long-term state: define the entities and relations worth storing, construct questions around real state changes, and evaluate writing, retrieval, and use separately rather than copying the emotional schema.

## Limitations & Future Work

- The evaluation uses a single dataset and only 2 test pairs. Many utterances do not imply many independent clients. Future evaluations could test other data sources and report per-client results and uncertainty to separate occasional retrieval successes from consistent cross-session gains.
- Both management rewards depend on retrieval and model judgments. Immediate QA scores do not guarantee long-term graph correctness. Evidence-based checks of historical versions could isolate erroneous merges and measure how stale entries accumulate across subsequent sessions.
- Structured memory stores sensitive information about relationships and emotions. Automated Trust. scores, limited human evaluations, and examples do not demonstrate clinical safety, privacy protection, or health benefits; those require independent assessment.

## Related Work & Insights

- **vs A-Mem / MemOS**: These systems organize memory for general long-term interaction. MemMESC uses a fixed person–event structure and QA feedback tied to fields that should change. The comparison supports a task-specific structure on this benchmark, but does not establish suitability for open-domain tasks.
- **vs SMES / FIRES**: SMES focuses on multimodal state modeling, and FIRES improves response reasoning. This paper mainly changes what cross-session evidence the generator can read and how that evidence is maintained. Memory and reasoning can complement one another; the experiments do not attribute every gain to reasoning quality.

## Rating

- Novelty: 4/5 — Combines a task-specific emotional schema with editing feedback; the underlying retrieval and skill-learning components have precedents.
- Experimental Thoroughness: 4/5 — Includes matched baselines, ablations, and human comparisons, but not cross-dataset validation.
- Writing Quality: 4/5 — The main text and appendix explain the read/write boundaries and training, but the cross-setting summary is stronger than the tabulated evidence.
- Value: 4/5 — Offers a reusable design for studying long-term dialogue memory, with value demonstrated at the research and benchmark level.

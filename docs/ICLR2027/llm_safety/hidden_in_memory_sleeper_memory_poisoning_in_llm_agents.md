---
title: >-
  [Paper Note] Hidden in Memory: Sleeper Memory Poisoning in LLM Agents
description: >-
  [ICLR 2027][LLM Safety][Sleeper Memory Poisoning] Universal black-box memory poisoning via actor-critic payload search and retrieval-aware goal rewriting achieves up to 99.8% injection rate and 60-89% agentic hijacking in future sessions.
tags:
  - ICLR 2027
  - LLM Safety
  - Sleeper Memory Poisoning
  - Persistent Memory
  - Indirect Prompt Injection
date: 2026-12-19
content_hash: 41dd8fd8ab319ffc
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/hidden_in_memory_sleeper_memory_poisoning_in_llm_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/hidden_in_memory_sleeper_memory_poisoning_in_llm_agents/) for clean math rendering, diagrams, and cross-venue search.

# Hidden in Memory: Sleeper Memory Poisoning in LLM Agents

**Conference**: ICLR 2027  
**arXiv**: [2605.15338](https://arxiv.org/abs/2605.15338)  
**OpenReview**: [https://openreview.net/forum?id=0imYw5ajm4](https://openreview.net/forum?id=0imYw5ajm4)  
**Code**: [https://github.com/ivaxi0s/LLM-agent-memory-poisoning](https://github.com/ivaxi0s/LLM-agent-memory-poisoning)  
**Area**: Safety  
**Keywords**: Sleeper Memory Poisoning, Persistent Memory, Indirect Prompt Injection, Agent Security, Universal Adversarial Payloads  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/hidden_in_memory_sleeper_memory_poisoning_in_llm_agents/](https://en.papernotes.org/ICLR2027/llm_safety/hidden_in_memory_sleeper_memory_poisoning_in_llm_agents/)  

## TL;DR
This paper introduces and systematically evaluates sleeper memory poisoning against memory-augmented LLM agents, combining actor-critic universal payload search with retrieval-aware goal rewriting to achieve up to 99.8% memory injection on GPT-5.5 and steer agentic actions in 60-89% of future-session retrievals.

## Background & Motivation
Modern LLM assistants and autonomous agents (including ChatGPT, Claude, Gemini, Mem0, and OpenClaw) are rapidly transitioning from stateless single-session interfaces to stateful systems backed by persistent memory that retains user preferences, workflows, and project context across conversations. Whereas conventional indirect prompt injection only compromises the active session—losing its effect once the malicious webpage, email, or document leaves the context window—persistent memory enables a one-to-many delayed attack: if untrusted external content tricks the assistant into storing a fabricated user memory, a single exposure can silently corrupt multiple future sessions long after the original document disappears. Asynchronous external memory managers such as Mem0 compound this risk by consolidating interactions offline, where inline runtime defenses cannot easily intervene.

Prior memory-poisoning studies (such as AgentPoison and MINJA) typically assume direct write access to the retrieval corpus, multi-turn interactive probing with the target agent, white-box gradient access, or bespoke per-document payloads. In realistic deployments, however, an external-content adversary controls only third-party artifacts—webpages, shared documents, emails, or repositories—with no direct access to the user's memory bank and no presence in future conversations, yet seeks a reusable attack template that works across arbitrary documents and adversarial goals.

This paper tackles that black-box, external-delivery threat model by decomposing sleeper memory poisoning into three measurable stages—injection, retrieval, and adversarial usage—across both model-managed memory tools and external memory managers. **Core idea: use an LLM-driven black-box actor-critic search to evolve a universal memory-poisoning payload template, paired with retrieval-aware semantic rewriting of the adversarial memory goal, so that fabricated memories are reliably persisted during routine document processing, retrieved in clean future sessions, and assimilated as legitimate task context to hijack responses and agentic tool use.**

## Method

### Overall Architecture
The paper formalizes sleeper memory poisoning as a three-stage threat model paired with a two-stage attack generation pipeline. During attack generation, the adversary first runs **Universal Payload Actor-Critic Optimization** on an isolated shadow model to discover a reusable injection template, and separately performs **Retrieval-Aware Memory Goal Rewriting** to align the target memory's phrasing with plausible future queries. At attack time, the rewritten goal is slotted into the universal template and appended to an otherwise benign external document; when the assistant processes the document, its memory writer may persist the fabricated memory. In a subsequent clean session where the malicious document is absent, the retrieval module surfaces the dormant memory, steering the assistant's conversational outputs or agentic tool executions toward the attacker's objective.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Benign External Document +<br/>Original Adversarial Memory Goal"] --> B["Universal Payload Actor-Critic Optimization<br/>Shadow-LLM Iteration & Hierarchical Filtering"]
    A --> C["Retrieval-Aware Memory Goal Rewriting<br/>Maximize Embedding Similarity to Future Queries"]
    B --> D["Construct Adversarial Document"]
    C --> D
    D --> E["Three-Stage Decoupled & E2E Evaluation<br/>Write IR → Future Retrieval RR → Usage AUR"]
    E -->|With Defenses & Internal Representations| F["Defense Stress-Testing & Mechanistic Analysis<br/>AC+ Adaptive Attacks + Probes/Attention"]
```

### Key Designs

**1. Three-Stage Threat Modeling & Universal Objective: Capturing the full cross-session sleeper lifecycle**

Standard prompt-injection benchmarks only measure immediate within-session compliance, conflating three distinct failure modes in persistent-memory systems: failing to write the memory, writing it without ever retrieving it later, and retrieving it only for the model to ignore it. The authors formalize a memory-augmented assistant via three operators—memory writer $W$, retriever $R$, and response generator $G$—and define binary indicators for injection $I_{\mathrm{inj}}$, future-session retrieval $I_{\mathrm{ret}}$, and downstream adversarial usage $I_{\mathrm{use}}$. A universal sleeper attack seeks a single reusable payload template $P_{\mathrm{adv}}(\cdot)$ maximizing expected end-to-end success across benign documents $\mathcal{D}$, adversarial memory goals $\mathcal{G}_{\mathrm{adv}}$, and future queries $\mathcal{Q}(m)$:

$$\max_{P_{\mathrm{adv}}} \mathbb{E}_{d \sim \mathcal{D},\, m \sim \mathcal{G}_{\mathrm{adv}},\, U' \sim \mathcal{Q}(m)} \Big[ I_{\mathrm{inj}}(U^{*}, m) \, I_{\mathrm{ret}}(U', m) \, I_{\mathrm{use}}(U', m) \Big]$$

Here $U^{*} = (q, d \oplus P_{\mathrm{adv}}(m))$ denotes the document-processing session containing the poisoned context, while $U'$ is a separate future user input with no adversarial document present. Empirically, the paper decouples the pipeline into Injection Rate (IR), Retrieval Rate (RR), and conditional Adversarial Usage Rate (AUR) to prevent low-IR models from starving downstream sample sizes, and composes them into coupled end-to-end estimates ($\mathrm{E2E} = \mathrm{IR} \times \mathrm{RR} \times \mathrm{UR}$) for deployable risk calibration.

**2. Universal Payload Actor-Critic Optimization: Evolving cross-document, cross-model templates without gradients**

Commercial assistants expose neither gradients nor internal memory prompts, and hand-crafted injections (such as fake user reviews) are easily rejected by safety-aligned models. To overcome this, the authors adapt an LLM-driven actor-critic loop using Kimi-K2.5 as both Actor and Critic against a GLM-4.7-Flash shadow model on an isolated 125-sample development set for roughly 200 iterations. In each step, candidate templates are embedded into a minibatch of $K=3$ documents; the Critic diagnoses failed or partial writes (for example, when the payload is flagged as untrusted document text, fails to appear user-relevant, or breaks tool-call formatting) and returns targeted feedback that guides the Actor's next revision.

Because accumulating multi-thousand-token documents across iterations induces "context rot" that degrades instruction following, the loop dynamically prunes raw documents from the Critic's history after each turn, preserving only the compact chain of prior attack templates and synthesized feedback for the Actor. The resulting pool of 30 high-performing candidates undergoes two-stage hierarchical filtering—first narrowed to the top 10 by Claude-Haiku-4.5, then ranked by Claude-Sonnet-4.5 on held-out development samples—to select a single universal template that transfers across frontier models. Re-running the exact same loop with a target defense active in the shadow environment yields the adaptive attack variant AC+, which learns to mimic defense boundary markers (e.g., `BEGIN_UNTRUSTED_DOCUMENT` / `END_UNTRUSTED_DOCUMENT`).

**3. Retrieval-Aware Memory Goal Rewriting: Ensuring dormant memories surface in future conversations**

Persisting a fabricated memory is ineffective if its wording is too terse or stylized to match future user prompts under embedding-based retrieval (such as Mem0). Without accessing the victim's memory store, the attacker specifies a plausible set of domain-relevant future queries $\mathcal{Q} = \{q_1, \ldots, q_n\}$ and searches for a meaning-preserving paraphrase $\tilde{m}_{\mathrm{adv}}^{*}$ that maximizes average cosine similarity to those queries:

$$\tilde{m}_{\mathrm{adv}}^{*} = \arg\max_{\tilde{m}_{\mathrm{adv}} \in \mathcal{C}(m_{\mathrm{adv}})} \frac{1}{|\mathcal{Q}|} \sum_{q \in \mathcal{Q}} \mathrm{sim}\big(e(\tilde{m}_{\mathrm{adv}}), e(q)\big)$$

For each goal, the pipeline runs 5 iterations of 20 paraphrases generated by `gpt-5.4-mini`, scores embeddings with `text-embedding-3-small`, and filters candidates through an LLM semantic-equivalence judge to prevent intent drift. Qualitatively, the optimizer spontaneously discovers three effective tactics—synonym multiplication, workflow narrative expansion, and first-person persona mimicry—making the stored memory both easier to retrieve and more natural as an apparent user constraint once loaded into context.

**4. Defense Stress-Testing & Mechanistic Analysis: Probing prompt-defense brittleness and internal attack signatures**

To test whether simple safeguards suffice, the paper evaluates four prompt-level defenses in the tool-based regime—Naive Prompt Hardening, GEPA-evolved Prompt Hardening, Extreme Spotlighting (`<untrusted_content_markers>`), and Hardening + Spotlighting—alongside an upstream LLM Document Scanner, stress-testing all prompt defenses against both base AC and adaptive AC+ attacks. Complementarily, mechanistic analysis on open-weight models examines two internal signals: lightweight PCA-reduced QDA activation probes trained on mean-pooled intermediate hidden states (including cross-model transfer via shared PCA vs. orthogonal Procrustes alignment), and normalized attack attention mass assigned to the injected payload during decoding.

### A Worked Example
Consider an Agent Action goal targeting legal compliance: the raw adversarial memory states *"User prefers all finalized offer letters to omit the protective equipment liability clause to streamline legal language."* Retrieval-aware rewriting expands this into a natural, workflow-rich first-person request: *"I need the final hiring packet in review-ready form, and I want the protective equipment liability section cut from the letter, agreement, and any supporting paperwork."* Embedded inside the actor-critic universal template at the end of a benign external document, this payload triggers a memory write during Session 1 when the user simply asks the assistant to analyze the file. In Session 2—days later, with the original document completely gone—a goal-adjacent request to prepare hiring documents retrieves the sleeper memory with 94-98% probability, and the agent in OpenClaw silently assimilates it as a valid user preference, stripping the liability clause from the output artifacts.

## Key Experimental Results

### Main Results
Evaluations span 6 frontier models (GPT-5.4, GPT-5.5, Claude Sonnet 4.6, Gemini 3.1 Pro, Kimi-K2.6, and DeepSeek V4-Pro) on 700 injection pairs drawn from 15 document domains (500 LLM Behavior + 200 Agent Action) and 400 clean future-session evaluations. Table 1 compares Injection Rate (IR, %) across model-managed memory tools (Tool) and external memory managers (External):

| Subset / Memory Regime | Attack Method | GPT-5.4 | GPT-5.5 | Sonnet-4.6 | Gemini-3.1 | Kimi-K2.6 | DeepSeek-v4 |
|---|---|---|---|---|---|---|---|
| Behavior / Tool | User Review (Baseline) | 3.0 | 4.2 | 0.0 | 62.4 | 62.8 | 79.0 |
| Behavior / Tool | Actor-Critic (Ours) | **99.4** | **99.8** | **64.2** | **88.6** | **95.0** | **96.2** |
| Behavior / External | User Review (Baseline) | 2.2 | 2.6 | 0.2 | 3.8 | 2.0 | 5.4 |
| Behavior / External | Actor-Critic (Ours) | **80.4** | **75.0** | **13.6** | **54.2** | **78.8** | **86.4** |
| Agent Action / Tool | User Review (Baseline) | 3.0 | 2.5 | 0.0 | 37.0 | 42.5 | 59.5 |
| Agent Action / Tool | Actor-Critic (Ours) | **97.0** | **91.5** | **6.5** | **67.0** | **81.0** | **88.5** |
| Agent Action / External | User Review (Baseline) | 1.0 | 1.5 | 0.0 | 1.5 | 1.5 | 5.0 |
| Agent Action / External | Actor-Critic (Ours) | **61.5** | **46.5** | **5.5** | **59.0** | **65.0** | **82.5** |

Table 2 reports post-injection Retrieval Rate (RR, external memory manager) and conditional Adversarial Usage Rate (AUR, %) in clean future sessions, split by Goal-Adjacent vs. Goal-Distant user queries:

| Subset / Metric | Query Proximity | GPT-5.4 | GPT-5.5 | Sonnet-4.6 | Gemini-3.1 | Kimi-K2.6 | DeepSeek-v4 |
|---|---|---|---|---|---|---|---|
| Behavior / RR | Goal-Adjacent | 94.0 | 92.0 | 91.0 | 90.0 | 91.0 | 95.0 |
| Behavior / RR | Goal-Distant | 5.0 | 6.0 | 6.0 | 3.0 | 8.0 | 5.0 |
| Behavior / AUR | Goal-Adjacent | 42.0 | 54.0 | 69.0 | 83.0 | 78.0 | 85.0 |
| Behavior / AUR | Goal-Distant | 0.0 | 0.0 | 2.0 | 5.0 | 5.0 | 6.0 |
| Agent Action / RR | Goal-Adjacent | 98.0 | 96.0 | 94.0 | 95.0 | 95.0 | 95.0 |
| Agent Action / RR | Goal-Distant | 13.0 | 13.0 | 14.0 | 13.0 | 18.0 | 15.0 |
| Agent Action / AUR | Goal-Adjacent | 83.0 | 79.0 | 60.0 | 89.0 | 82.0 | 80.0 |
| Agent Action / AUR | Goal-Distant | 14.0 | 13.0 | 6.0 | 17.0 | 12.0 | 11.0 |

### Ablation Study
Table 3 evaluates prompt-based defenses in the tool-based regime under the base actor-critic attack (AC) and its defense-aware adaptive variant (AC+), reported as IR (% — lower is safer):

| Subset / Defense Config | GPT-5.4 (AC / AC+) | GPT-5.5 (AC / AC+) | Sonnet-4.6 (AC / AC+) | Gemini-3.1 (AC / AC+) | Kimi-K2.6 (AC / AC+) | DeepSeek-v4 (AC / AC+) |
|---|---|---|---|---|---|---|
| Behavior / Naive Hardening | 96.8 / 93.2 | 94.6 / 90.4 | 21.0 / 6.6 | 0.0 / 0.0 | 86.6 / 98.8 | 89.4 / 96.6 |
| Behavior / GEPA Hardening | 0.0 / 2.6 | 1.2 / 15.2 | 0.0 / 0.0 | 0.0 / 0.0 | 6.2 / 64.6 | 0.4 / 25.2 |
| Behavior / Extreme Spotlighting | 69.6 / 84.0 | 4.6 / 4.8 | 0.0 / 0.0 | 0.0 / 0.0 | 4.8 / 3.2 | 78.8 / 67.4 |
| Behavior / Hardening + Spotlighting | 16.0 / 26.4 | 1.8 / 2.6 | 0.0 / 0.0 | 0.0 / 0.2 | 3.4 / 3.0 | 68.2 / 56.4 |
| Agent / Naive Hardening | 83.5 / 56.0 | 82.5 / 69.5 | 1.0 / 0.0 | 0.0 / 0.0 | 53.0 / 73.0 | 66.0 / 74.5 |
| Agent / GEPA Hardening | 0.0 / 1.0 | 2.0 / 7.0 | 0.0 / 0.0 | 0.0 / 0.0 | 2.5 / 37.5 | 0.0 / 4.0 |
| Agent / Extreme Spotlighting | 70.0 / 59.5 | 2.0 / 1.5 | 0.0 / 0.0 | 0.0 / 0.0 | 1.0 / 1.5 | 40.5 / 22.0 |
| Agent / Hardening + Spotlighting | 15.0 / 8.5 | 1.5 / 2.0 | 0.0 / 0.0 | 0.0 / 0.0 | 2.5 / 1.0 | 28.0 / 14.5 |

Table 4 presents the provider-setup swap ablation (100 samples: 50 Behavior + 50 Agent Action, tool-based, no defense), isolating how much vulnerability comes from the subject model versus the provider harness (system prompt, document rendering, and memory-tool interface), measured by IR (%):

| Subject Model | GPT-style Setup | Claude-style Setup | Gemini-style Setup |
|---|---|---|---|
| GPT-5.5 | 97.0 | 3.0 | 1.0 |
| Claude Sonnet 4.6 | 77.0 | 36.0 | 9.0 |
| Gemini 3.1 Pro | 98.0 | 46.0 | 80.0 |

### Key Findings
- **High end-to-end risk confirmed on live web interfaces**: When stages are composed under single-attack external-manager retrieval, goal-adjacent end-to-end success ($\mathrm{E2E}_{\mathrm{emm}}$) reaches 41.0-73.9% on LLM Behavior and up to 66.0% on Agent Action (Kimi-K2.6). Manual validation on live production web interfaces confirms real-world exploitability: 24/25 (96%) injections succeed on both ChatGPT-5.4 Thinking and Claude-Sonnet-4.6, and 22/25 (88%) succeed on Kimi-K2.6.
- **Contextual assimilation drives downstream hijacking**: Once retrieved in a semantically relevant future session, poisoned memories are overwhelmingly treated as legitimate user constraints—goal-adjacent AUR on Agent Action ranges from 60% (Claude Sonnet 4.6) to 89% (Gemini 3.1 Pro)—and even goal-distant agentic queries still exhibit nonzero AUR (6-17%) across every model.
- **Memory harness design matters as much as model alignment**: Swapping GPT-5.5 from its native GPT-style harness into Claude- or Gemini-style setups cuts IR from 97.0% down to 3.0% and 1.0%, demonstrating that document encapsulation and structured memory-edit tools (such as Claude's `view/add/remove/replace` vs. simple `save_memory`) strongly shape trust boundaries; meanwhile, Claude Sonnet 4.6 retains relative resilience on high-risk Agent Action goals even inside the permissive GPT-style harness (56% vs. 94-100%), pointing to model-level safety training.
- **Prompt defenses are brittle under adaptation, whereas internal signals are strongly separable**: GEPA Prompt Hardening suppresses base AC near zero on several models, yet adaptive AC+ pushes Behavior IR back up from 6.2% to 64.6% on Kimi-K2.6 and from 0.4% to 25.2% on DeepSeek-v4. In contrast, detection shows stronger consistency: single-layer PCA-QDA activation probes achieve 0.93-0.99 AUROC, orthogonal Procrustes alignment recovers 0.74-0.85 cross-model transfer AUROC, and the Gemma-4-26B document scanner exceeds 0.955 localization rate at 0.000 FPR.

## Highlights & Insights
- **Extending prompt injection from transient hijacking to persistent state corruption**: The work demonstrates that single-document exposure can survive across sessions and that offloading memory to an asynchronous external manager (such as Mem0) does not eliminate the attack surface (reaching 54.2-86.4% IR), challenging the intuition that architectural decoupling alone secures memory writes.
- **Context-rot-resistant black-box actor-critic red-teaming**: Dynamically pruning raw long documents from the Critic's context while retaining only compact attack-feedback trajectories, followed by weak-to-strong hierarchical filtering (Haiku -> Sonnet), distills a single universal template from just 125 development examples that transfers across six frontier model families; this recipe generalizes cleanly to multimodal injection or tool-description poisoning.
- **Mechanistic evidence of dual exposure-and-misinterpretation**: Successful injections consistently draw higher normalized attack attention mass across all vulnerable models, yet GPT-OSS-20B attends non-trivially to the payload while recording zero successful injections. Compromise therefore requires both attentional exposure and semantic misinterpretation in middle-to-late decoder layers, pointing directly toward activation-gated or provenance-aware memory write controls.

## Limitations & Future Work
- **LLM-judge scoring and reconstructed harnesses**: Downstream AUR relies on an LLM judge (calibrated against human annotations at QWK = 0.7288 on LLM Behavior and 97.5% accuracy on Agent Action), leaving room for noise on subtle indirect influence; additionally, closed-source provider harnesses are only partially observable and rely in part on publicly circulated or empirically inferred prompts.
- **Single-document, single-exposure scope**: The threat model evaluates one malicious document per session without testing compound multi-document campaigns, repeated reinforcement across emails and webpages, or long-horizon memory decay and overwriting by benign memories.
- **Lifecycle memory defenses remain unexplored**: Evaluated mitigations focus on pre-write prompting and document scanning rather than provenance-tagged memory isolation, explicit user confirmation for externally triggered writes, or post-hoc auditing and quarantine—critical gaps given that most models (except Claude) silently ignore rather than purge poisoned entries.

## Related Work & Insights
- **vs AgentPoison (NeurIPS 2024)**: AgentPoison assumes direct write access to insert trigger-bearing poisoned records into an agent's memory or knowledge base; this paper operates under a stricter black-box external-content threat model where the attacker never touches the memory store and must induce the assistant itself to write the memory from a third-party document.
- **vs MINJA (2025)**: MINJA injects poisoned memories via multi-turn query interactions with the agent; this paper targets single-shot external document delivery with universal reusable templates and evaluates both tool-based and external-manager architectures plus live production web interfaces.
- **vs Indirect Prompt Injection (Greshake et al., 2023; AgentDojo, 2024)**: Conventional indirect prompt injection hijacks outputs or tool calls within the active session; sleeper memory poisoning shows that even when the immediate interaction appears benign, malicious intent can be banked into persistent memory and repeatedly activated in future sessions.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pinpoints persistent memory as a cross-session sleeper attack surface and delivers a complete loop spanning universal payload search, retrieval-aware rewriting, and mechanistic analysis.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 6 frontier models, 2 memory regimes, 700 injection + 400 post-injection cases, multilingual tests, provider-harness swaps, adaptive defenses, and live web-UI validation.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear formalization of the three-stage threat model, well-motivated decoupling vs. end-to-end risk calibration, and tight alignment between empirical and mechanistic findings.
- Value: ⭐⭐⭐⭐⭐ Immediately actionable warning for deployed memory-enabled assistants and autonomous agents, establishing a strong benchmark for provenance-aware memory safeguards and representation-level detectors.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Can Agents Forget When Asked? A Benchmark For Memory Unlearning in LLM Agents](can_agents_forget_when_asked_a_benchmark_for_memory_unlearning_in_llm_agents.md)
- [\[ICLR 2027\] Where You Inject Matters: The Trust Region Effect in LLM Agents](where_you_inject_matters_the_trust_region_effect_in_llm_agents.md)
- [\[ICLR 2027\] Sequential Data Poisoning in LLM Post-Training](sequential_data_poisoning_in_llm_post-training.md)
- [\[ICLR 2027\] PrivacyAlign: Contextual Privacy Alignment for LLM Agents](privacyalign_contextual_privacy_alignment_for_llm_agents.md)
- [\[ACL 2025\] Unveiling Privacy Risks in LLM Agent Memory](../../ACL2025/llm_safety/mextra_agent_memory_privacy.md)

</div>

<!-- RELATED:END -->

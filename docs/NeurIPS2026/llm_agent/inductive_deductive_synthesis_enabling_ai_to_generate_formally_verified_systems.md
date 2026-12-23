---
title: >-
  [Paper Note] Inductive Deductive Synthesis: Enabling AI to Generate Formally Verified Systems
distinctions: [Oral]
description: >-
  [NeurIPS 2026][LLM Agent][formal verification] Inductive Deductive Synthesis (IDS) uses proof-checker feedback to build implementations and proofs together, and benchmarks to select efficient candidates. It produced verified implementations for all seven distributed key-value store consistency specifications in the evaluation.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "formal verification"
  - "inductive deductive synthesis"
  - "distributed systems"
  - "neuro-symbolic systems"
  - "LLM agents"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/inductive_deductive_synthesis_enabling_ai_to_generate_formally_verified_systems/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/inductive_deductive_synthesis_enabling_ai_to_generate_formally_verified_systems/) for clean math rendering, diagrams, and cross-venue search.

# Inductive Deductive Synthesis: Enabling AI to Generate Formally Verified Systems

**Conference**: NeurIPS 2026  
**arXiv**: [2605.23109](https://arxiv.org/abs/2605.23109)  
**OpenReview**: [https://openreview.net/forum?id=jp8UqwXlAw](https://openreview.net/forum?id=jp8UqwXlAw)  
**Code**: [https://github.com/skydiscover-ai/skydiscover](https://github.com/skydiscover-ai/skydiscover)  
**Area**: LLM Agent  
**Keywords**: formal verification, inductive deductive synthesis, distributed systems, neuro-symbolic systems, LLM agents  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/inductive_deductive_synthesis_enabling_ai_to_generate_formally_verified_systems/](https://en.papernotes.org/NeurIPS2026/llm_agent/inductive_deductive_synthesis_enabling_ai_to_generate_formally_verified_systems/)  

## TL;DR
Inductive Deductive Synthesis (IDS) uses proof-checker feedback to build implementations and proofs together and benchmarks to select efficient candidates: it passed 7/7 distributed key-value store consistency specifications, versus 2/7 for each of two general-purpose coding agents.

## Background & Motivation
Tests cover only the executions they actually run. For a distributed key-value store, passing typical read and write sequences does not show that a consistency property holds under every message interleaving allowed by the specification. A machine-checkable proof can cover all relevant executions in the model, but constructing one often takes substantial expert effort.

The paper observes that general-purpose coding agents tend to settle on an implementation before attempting the proof. By the time a proof exposes a state representation that makes induction difficult, local fixes are often not enough. **IDS advances implementation and proof together: repair the current step when a local check fails, and reconsider the implementation representation when the proof remains stuck.**

## Method

### Overall Architecture
Given a human-written interface and consistency specification, a coordinator runs parallel deductive synthesis agents (DSAs) that build implementations and proofs through **Joint incremental synthesis**. An inductive synthesis agent (ISA) handles stalls and slow candidates through **Strategy revision**. **Early performance benchmarking** need not wait for proof closure, but only candidates that pass the **Closure audit** are eligible for delivery. The coordinator selects the eligible candidate with the best measured performance within the budget (§§3–4, Appendix F).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Interface and specification"] --> B["Joint incremental synthesis<br/>DSA and Rocq checks"]
    B -->|Search stalls| C["Strategy revision<br/>ISA proposes or reloads"]
    C -->|New advice or design| B
    B -->|Implementation runs| D["Early performance benchmarking"]
    D -->|Performance feedback| C
    B -->|Proof closes| E["Closure audit"]
    E -->|Audit passes| F["Verified implementation and proof<br/>Selected by measured performance"]
```

### Key Designs

**1. Joint incremental synthesis: Type-checking allows holes, but does not prove them**

A DSA maintains a partial implementation and a partial proof at the same search node rather than freezing the code before starting the proof. It can fill in a definition, close an obligation, or introduce a helper lemma to break up a large goal. Unfinished definitions or lemmas temporarily use `Admitted`. Rocq checks whether the file type-checks with those provisional assumptions; it neither proves the deferred claims nor guarantees that the branch can eventually close. A checked state is a point to return to. On failure, the current goal, local hypotheses, and tactic backtrace where available help the DSA decide whether to repair or revert.

For the distributed tasks, the goal is not to validate a set of test traces but to prove **forward simulation**: starting from related concrete and abstract states, each implementation step has a matching step in the specification that preserves the relation. This gives observable trace inclusion: every observable implementation trace is allowed by the specification (Appendix F.1). The reverse is not required: the implementation need not realize every allowed trace, and inclusion alone does not guarantee liveness or completeness of the specification.

**2. Strategy revision: Distinguish a difficult lemma from a representation that makes proofs difficult**

If the overall design still looks promising but an obligation remains stuck, the ISA's Proposer uses the broader proof context to suggest helper lemmas or a decomposition. If the strategy repeatedly stalls or the runnable implementation is too slow, the Reloader uses the coordinator's history of attempts and failures to propose a new high-level design and restart a DSA with it. It changes the search direction for the implementation and proof, not the original specification. A failed attempt does not establish mathematical unprovability.

**3. Early performance benchmarking: Feed runtime costs back into search without changing the proof criterion**

Once the implementation is runnable, the coordinator can extract it from Gallina to OCaml and measure throughput and p99 latency even before proof closure. The results can prompt the ISA to try another representation. For example, replacing a chain of closures that deepens with every write with a map that grows with distinct keys rather than write history avoids making reads walk that history. These measurements characterize the tested runtime and workload; they do not substitute for a correctness proof.

**4. Closure audit: Check for unresolved assumptions and known vacuous solutions**

After proof closure, the coordinator checks for remaining holes or unproven declarations, successful builds, and adherence to the fixed specification and interface. It also screens for known patterns of vacuous proofs or degenerate implementations. The audit answers a different question from the kernel check: a theorem can hold without constraining the intended behavior. Pattern checks are not proof that the specification captures every requirement.

### A Worked Example
In Chapar's causal consistency proof, delivery of a remote message must preserve transitive dependencies: the replica has already observed the updates it depends on before applying the message. The first design kept each replica's state in one global object, so the delivery lemma had to reason about multiple keys and in-flight messages across replicas together. After a restart, the design stored entries by key, each with sender information, a sender clock, and a dependency vector. That layout let the proof break down into lemmas about messages, store entries, and replica clocks. The final artifact contains 3,037 lines of Rocq and 79 lemmas closed with `Qed` (§5.2, Appendix B Table 4); the line count covers the whole artifact, not just the proof.

## Key Experimental Results

### Main Results
The seven Rocq consistency specifications come from Chapar (one) and the authors' IDS suite (six). Table 1 reports three runs per specification. A successful run must close the Rocq proof, pass the audit, and run the extracted OCaml program on the harness. A specification passes with at least 2/3 successes. Both coding-agent baselines use the same prompt as IDS's DSA and the same per-specification budgets; exhausting either budget counts as failure. Backends differ: IDS primarily uses Codex (GPT-5.4), whereas the other baseline uses Opus 4.6 (§5.1).

| Specification | Codex successes | Claude Code successes | IDS successes | IDS time (hours) | IDS cost (USD) |
|---|---:|---:|---:|---:|---:|
| Chapar CC | 0/3 | 0/3 | 3/3 | 10 | 148 |
| RYW | 3/3 | 3/3 | 3/3 | 2 | 52 |
| MR | 0/3 | 0/3 | 3/3 | 7 | 102 |
| MW | 2/3 | 3/3 | 3/3 | 3 | 58 |
| RYW+MW | 0/3 | 1/3 | 3/3 | 5 | 93 |
| IDS suite CC | 0/3 | 0/3 | 2/3 | 11 | 155 |
| LCC | 0/3 | 0/3 | 3/3 | 10 | 136 |
| **Specifications passed / Table 1 totals** | **2/7** | **2/7** | **7/7** | **48** | **744** |

Table 1 defines per-specification time as median wall-clock time to success and cost as median dollars per run; IDS averages about 6.8 hours and 106 dollars per specification. The source table also lists times for baseline entries with 0/3 successes, but its caption does not explain how those failure times are aggregated, so they are not completion times. The reported 1.6× speed and 17% lower cost compare only RYW and MW, the two specifications both baselines pass.

| Benchmark (Appendix E Table 7) | Task | Prior best | Codex | Claude Code | IDS |
|---|---|---:|---:|---:|---:|
| DafnyBench | Verification annotations | 52/100 | 78/100 | 76/100 | 88/100 |
| miniCodeProps | Proof | 49/100 | 80/100 | 86/100 | 100/100 |
| Verus-Bench | Verification annotations | 137/150 | 148/150 | 148/150 | 149/150 |
| CoqStoq | Proof | 28/100 | 46/100 | 51/100 | 97/100 |
| VERINA | Code and proof | 38/189 | 136/189 | 149/189 | 176/189 |
| AlgoVeri (Dafny) | Code and annotations | 31/77 | 51/77 | 56/77 | 65/77 |
| CloverBench | Code and annotations | — | 62/62 | 62/62 | 62/62 |

The first four supply the implementation and specification and test only the DSA. The three 100-task evaluations use the hardest DafnyBench tasks, the miniCodeProps sorting split, and the hardest CoqStoq tasks, respectively. The last three also require code generation but remain function- or algorithm-level evaluations, not tests of distributed concurrency. All three methods tie on CloverBench; the earlier Clover work addressed a different task and is not directly comparable.

### Ablation Study
Table 2 reports three runs per distributed specification; the rows below aggregate the counts using the same passing criterion. VERINA counts are out of 189 tasks. The no-audit condition still counts only successes that pass a retrospective audit, not everything the verifier appears to accept without it.

| Configuration | Distributed successes (of 21 runs) | Specifications passed (of 7) | VERINA (of 189 tasks) |
|---|---:|---:|---:|
| Full IDS | 20 | 7 | 176 |
| −J: implementation before proof | 4 | 1 | 160 |
| −P: no Proposer | 5 | 2 | 150 |
| −R: no Reloader | 8 | 3 | 167 |
| −A: no closure audit | 7 | 2 | 176 |
| −VF: accept/reject feedback only | 1 | 0 | 110 |

−VF keeps the verifier and removes its structured diagnostics. In this ablation, no distributed specification met the 2/3 threshold, and VERINA passed 66 fewer tasks. With −J, only RYW met the threshold. These interventions show the value of the feedback and joint search in this setup; they do not prove that fixed-code proving is generally infeasible. −PF is a separate performance comparison. At 60% writes, Figure 5 compares six specifications with reference implementations: full IDS achieved 1.42× the throughput of the no-performance-feedback variant on average. Table 2 does not give closure counts for −PF.

### Key Findings
- **Runtime performance is measured separately from proof correctness.** The Google Cloud testbed used 5 VMs; the standard workload used 4 parallel workers with 1,000 random operations each, sweeping the write rate. A separate sweep at 50% writes went up to 20,000 operations per worker. Section 5.3 reports up to roughly 3× throughput over Chapar's vector-clock reference and roughly 1.4× for IDS suite CC and MR. Appendix D attributes Chapar's gap mainly to bytes sent over the network and IDS suite CC's gap to avoiding closure chains, not the same mechanism.
- **A timeout is not a comparable measurement of zero throughput.** At 60% writes, IDS achieved 152 and 139 kops/s (thousands of operations per second) on MW and RYW+MW, respectively. Their references hit the 180-second cap at every measured write rate. In RYW the direction depends on workload, with a gap of about 20% or less in either direction; LCC has no expert reference (Appendix D).

## Highlights & Insights
- The useful proof signal is not just failure, but which subgoal is stuck under which assumptions. Chapar shows how changing representation can turn a hard global property into lemmas that can be handled separately.
- The original Chapar verification reportedly took 9–12 months of expert effort; IDS produced an implementation and proof for the existing specification in 10 hours at a cost of 148 dollars. This illustrates the potential for automation, not a controlled comparison of equal human and machine workloads.

## Limitations & Future Work
- **The specification remains the bottleneck.** The paper assumes a human-written Rocq specification. The proof covers the stated specification and execution model; it does not show that they capture every real requirement or independently verify OCaml extraction, deployment, or runtime performance.
- **System-level evidence comes from key-value stores.** The seven specifications omit dynamic scaling, reconfiguration, fault recovery, and logging or observability. Cross-language results cover smaller tasks and do not establish that the full systems workflow transfers unchanged to other domains.
- **Future work.** The authors propose eliciting specifications through iterative dialogue and counterexamples, or recovering specifications from existing systems. Neither direction is validated here.

## Related Work & Insights
- Test-driven coding agents get feedback from sampled executions. IDS also searches using feedback, but uses machine-checked proofs to constrain all executions modeled by the supplied specification.
- Classical deductive synthesis and counterexample-guided inductive synthesis motivate the two search levels. Here, language models propose new implementation and proof strategies.
- Fixed-implementation provers search for proofs. IDS can also change the implementation representation until its proof obligations become tractable.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ (Pioneers joint incremental code-and-proof synthesis for complex distributed systems, transforming verification into an active synthesis guide)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Evaluated across 7 distributed consistency specifications, 7 cross-language proof benchmarks, comprehensive ablations, and 5-VM cloud cluster stress testing)
- Writing Quality: ⭐⭐⭐⭐⭐ (Exceptionally well-structured, precise in formal definitions, and lucid in detailing failure modes and representation pivots)
- Value: ⭐⭐⭐⭐⭐ (Marks a seminal step toward autonomous generation of formally verified critical infrastructure software, drastically lowering the adoption barrier for formal methods)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SkillGen: Verified Inference-Time Agent Skill Synthesis](skillgen_verified_inference-time_agent_skill_synthesis.md)
- [\[ACL 2025\] Theorem-of-Thought: A Multi-Agent Framework for Abductive, Deductive, and Inductive Reasoning in Language Models](../../ACL2025/llm_agent/theorem-of-thought_a_multi-agent_framework_for_abductive_deductive_and_inductive.md)
- [\[NeurIPS 2026\] Recursive Multi-Agent Systems](recursive_multi_agent_systems.md)
- [\[NeurIPS 2026\] Mental-Models for Multi-Agent Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/mental_models_for_multi_agent_systems/)
- [\[ACL 2026\] Verified Critical Step Optimization for LLM Agents](../../ACL2026/llm_agent/verified_critical_step_optimization_for_llm_agents.md)

</div>

<!-- RELATED:END -->

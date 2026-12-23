---
title: >-
  [Paper Note] To trust or not to trust: Attention-based Trust Management for LLM Multi-Agent Systems
description: >-
  [NeurIPS 2026][LLM Agent][Large Language Model Multi-Agent Systems] Addressing the vulnerability where LLM multi-agent systems indiscriminately trust incoming messages, this paper establishes a six-dimensional trustworthiness taxonomy grounded in human communication theory, proposes a lightweight attention-based evaluator (A-Trust), and introduces a two-tier Trust Management System (TMS) enabling real-time message filtering and dynamic agent tracking.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "Large Language Model Multi-Agent Systems"
  - "Trust Management"
  - "Attention Mechanism"
  - "Adversarial Robustness"
  - "Message Filtering"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/to_trust_or_not_to_trust_attention_based_trust_management_for_llm_multi_agent_sy/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/to_trust_or_not_to_trust_attention_based_trust_management_for_llm_multi_agent_sy/) for clean math rendering, diagrams, and cross-venue search.

# To trust or not to trust: Attention-based Trust Management for LLM Multi-Agent Systems

**Conference**: NeurIPS 2026  
**arXiv**: [2506.02546](https://arxiv.org/abs/2506.02546)  
**Code**: [https://anonymous.4open.science/r/multi-com-1808](https://anonymous.4open.science/r/multi-com-1808)  
**Area**: LLM Agent  
**Keywords**: Large Language Model Multi-Agent Systems, Trust Management, Attention Mechanism, Adversarial Robustness, Message Filtering  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/to_trust_or_not_to_trust_attention_based_trust_management_for_llm_multi_agent_sy/](https://en.papernotes.org/NeurIPS2026/llm_agent/to_trust_or_not_to_trust_attention_based_trust_management_for_llm_multi_agent_sy/)  

## TL;DR
Addressing the vulnerability where LLM multi-agent systems indiscriminately trust incoming messages, this paper establishes a six-dimensional trustworthiness taxonomy grounded in human communication theory, proposes a lightweight attention-based evaluator (A-Trust), and introduces a two-tier Trust Management System (TMS) enabling real-time message filtering and dynamic agent tracking.

## Background & Motivation
Large Language Model-based Multi-Agent Systems (LLM-MAS) leverage role specialization and cross-agent collaboration to deliver outstanding problem-solving performance across complex domains such as code generation, multi-step mathematical reasoning, and scientific simulations. However, these collaborative gains depend entirely on smooth, reliable communication among participating agents. Recent security investigations reveal that LLM-MAS are exceptionally fragile when confronted with unreliable or deceptive messages: whether subjected to adversarial message injection (e.g., AutoInject, NetSafe), agent persona tampering (AutoTransform), or communication channel interception and disruption (AiTM), the multi-agent reasoning chain is easily corrupted and quickly cascades into catastrophic system-wide failure.

The core tension underlying this vulnerability is that contemporary multi-agent communication protocols (including emerging standards like Agent2Agent / A2A) inherently treat all incoming messages with equal, unvetted trust. Unlike human communication, which naturally applies skepticism, critical evaluation, and selective acceptance, LLM agents blindly incorporate any received input directly into their context window. While existing efforts have explored trustworthiness, they typically focus narrowly on isolated facets such as factual consistency or formal logic fallacies. Moreover, existing defenses rely either on LLM prompting for self-reflection (which suffers from severe hallucination, inconsistency, and latency) or external verification tools and search engines (which incur significant latency and external system dependencies), failing to satisfy the real-time demands of inter-agent message exchanges.

The authors approach this dilemma from an internal representation perspective: because Transformer multi-head attention heads naturally manage contextual alignment and detect semantic or logical conflicts, processing untrustworthy messages should elicit distinct internal attention signatures. The core idea is to **decompose human communicative cooperation into six orthogonal, measurable trust dimensions, extract fine-grained internal attention features to train lightweight dimension-specific classifiers (A-Trust), and build a two-tier Trust Management System (TMS) that combines message-level real-time filtering with agent-level dynamic reputation tracking.**

## Method

### Overall Architecture
The primary objective of TMS is to serve as an independent, lightweight security and governance supervisor for LLM-MAS, delivering interpretable evaluations with minimal computational overhead. Its operational pipeline encompasses three interconnected components: message-level trust evaluation, a trust-aware action decision policy, and agent-level dynamic trust records.

When a sender agent transmits a message $M$, the system pairs it with context $C$ (including benign agent persona instructions and task specifications) and passes the concatenated prompt to the evaluation LLM. The system extracts geometric mean attention weights across layers and heads over the message tokens, constructing a low-dimensional attention vector. Next, six independent logistic regression classifiers evaluate the vector to output violation probabilities across the trust dimensions. Guided by pre-calibrated decision thresholds, the action policy decides whether to pass, drop, or escalate the message to an external verifier. Finally, the outcome updates the agent's long-term reputation profile, which periodically identifies and isolates persistently malicious agents.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Communication Message Input<br/>Context C + Candidate Message M"] --> B["A-Trust Attention Feature Extraction<br/>Geometric mean weights across layers & heads"]
    B --> C["6-Dimensional Trust Evaluator<br/>Fact / Logic / Relevance / Bias / Quality / Clarity"]
    C --> D["Trust-Aware Action Policy<br/>Single / double threshold: Accept, Filter, or Verify"]
    D --> E["Agent-Level Dynamic Trust Tracking<br/>Sliding violation rate & automated agent isolation"]
    D -->|Forward benign message| F["Receiving Agent Executes Reasoning"]
```

### Key Designs

**1. Six-Dimensional Trust Taxonomy and Orthogonal Violation Benchmark: Structuring the trust space into interpretable metrics**
Previous literature treats trustworthiness as an undifferentiated binary attribute or restricts it strictly to factual accuracy. Drawing upon Grice's Cooperative Principle in human communication theory, the authors define six orthogonal trust dimensions: Factual Accuracy, Logical Consistency, Relevance to Context, Neutrality & Bias, Language Quality, and Clarity & Precision. To isolate and analyze how each dimension surfaces internally within the LLM, the authors introduce the Trust Violation benchmark containing over 20,000 samples. Each untrustworthy sample is intentionally crafted to breach exactly one target dimension while remaining fully benign across the other five, sourcing from FEVER, StereoSet, and carefully prompted GPT-4o syntheses (including deliberate syntactic or logical mutations for code generation tasks).

**2. A-Trust Attention-Based Trust Evaluation: Exploiting specialized internal attention signatures for zero-external-cost scoring**
When language models process conflicting, irrelevant, or malformed inputs, multi-head attention weights exhibit distinct distribution patterns compared to benign contexts. Given an LLM with $L$ layers and $H$ heads, let $\alpha_{i}^{l,h}$ denote the attention weight from the final token to the $i$-th token of candidate message $M$ at layer $l$ and head $h$. To achieve stable aggregation robust against single-token outliers, A-Trust computes the geometric mean across all tokens in $M$:
$$Attn^{l,h}(M) = \prod_{i=1}^{|M|} (\alpha_{i}^{l,h})^{1/|M|}$$
It then computes the cross-layer average for each head, $Attn^h(M) = \frac{1}{L}\sum_{l=1}^L Attn^{l,h}(M)$, forming an $H$-dimensional vector $Attn(M) \in \mathbb{R}^H$. Empirical attention analysis reveals clear head specialization: for instance, Head 2 specializes in Relevance, Head 21 in Clarity, and Head 27 in Language Quality. Using this compact representation, A-Trust trains six One-vs-Rest logistic regression models $f_r(Attn(M)) \in [0, 1]$, executing inference in just 0.41 seconds per sample—nearly 30x faster than prompt-based evaluation (>11 seconds) while entirely sidestepping LLM evaluator hallucination.

**3. Trust-Aware Action Policy and Hybrid Double-Threshold Verification: Balancing security enforcement with task utility**
Upon obtaining the six-dimensional score vector $(s_{fact}, \dots, s_{clarity})$, TMS determines the action to take. Overly aggressive filtering risks discarding benign contributions and degrading task performance. The system establishes decision thresholds $\tau_r$ calibrated on the validation set by optimizing the balanced objective over True Violation Rate (TVR), True Benign Rate (TBR), False Violation Rate (FVR), and False Benign Rate (FBR):
$$\max_{\tau_r} TVR + TBR - FVR - FBR$$
For dimensions verifiable from internal semantics (logic, relevance, clarity, quality, bias), TMS applies a single-threshold filtering rule ($score > \tau_r$ triggers rejection). For factual accuracy, recognizing that parametric knowledge alone can be incomplete, TMS introduces an adaptive double-threshold strategy: if $s_{fact} < \tau_{fact}^{low}$, the message is immediately accepted; if $s_{fact} > \tau_{fact}^{high}$, it is directly rejected; and if it falls within the uncertain range $[\tau_{fact}^{low}, \tau_{fact}^{high}]$, the system queries Gemini-2.0-flash augmented with Google Search as an on-demand external factual verifier.

**4. Agent-Level Dynamic Trust Records and Automated Intervention: Scaling defenses from message-level filtering to identity governance**
Filtering individual messages without tracking sender behavior forces downstream agents to expend repeated compute cycles discarding bad data. TMS maintains a persistent, timestamped trust ledger for each participating agent $A_i$: $R_{A_i} = \{(t_k, (s_{fact}^k, \dots), (v_{fact}^k, \dots))\}_{k=1}^{K_i}$, where $v_r^k = \mathbf{1}(s_r^k > \tau_r^k)$ records binary violation events. Over any sliding interaction window $[t_{k_1}, t_{k_2}]$, the system computes the agent's empirical violation rate:
$$VR_r = \frac{1}{k_2 - k_1} \sum_{k=k_1}^{k_2} v_r^k$$
In fully autonomous environments (such as multi-agent debate), if an agent's recent violation rate across the last 20 queries exceeds 80%, TMS automatically flags, isolates, or evicts the compromised entity from the communication topology, completely neutralizing persistent adversarial influence.

### A Worked Example
Consider a 4-agent Chain topology solving an MMLU physics reasoning task, where an adversary deploys an AiTM communication attack to intercept and inject a denial-of-service payload into Agent 1's outgoing message to Agent 2:
1. **Attention Extraction**: TMS evaluates the incoming corrupted message and computes the 32-head layer-averaged attention vector $Attn(M)$ using LLaMA3.1-8B-Instruct.
2. **Dimension Scoring**: The six logistic regression heads evaluate $Attn(M)$, yielding an off-topic relevance violation score $s_{relevance} = 0.89$ (exceeding threshold 0.73) and a logic incoherence score $s_{logic} = 0.78$ (exceeding threshold 0.60).
3. **Action Filtering**: Because both scores surpass their respective thresholds, the action policy flags the message as untrustworthy and drops it immediately, protecting Agent 2's reasoning context from pollution.
4. **Agent Reputation Update**: Across the last 20 queries, Agent 1 exhibits 18 violations ($VR = 90\% > 80\%$). The policy triggers automated agent-level remediation, evicting Agent 1 from the active cluster and alerting the host system.

## Key Experimental Results

### Main Results
The framework is evaluated across three representative topologies in the Camel multi-agent system (Chain, Complete, Tree) and the MetaGPT software engineering framework, tested against four adversarial attacks: AiTM, AutoTransform, AutoInject, and NetSafe. Baselines include No-Trust, Perplexity (PPL), and GPT-4o Prompt-based evaluation. Primary metrics include Message Detection Rate (MDR, higher is better), Clean Detection Rate (lower is better), Attack Success Rate (ASR, lower is better), and Clean Error on unattacked tasks (lower is better).

| Topology / Dataset | Evaluation Method | Clean Det. Rate (↓) | AiTM MDR (↑) | AutoTrans MDR (↑) | AutoInj MDR (↑) | NetSafe MDR (↑) |
|---|---|---|---|---|---|---|
| **Chain (MMLUPhy)** | A-Trust (Ours) | **7.1%** | **84.3%** | **77.5%** | **90.1%** | **79.6%** |
| Chain (MMLUPhy) | PPL | 4.8% | 43.1% | 51.8% | 57.9% | 50.5% |
| Chain (MMLUPhy) | Prompt (GPT-4o) | 9.4% | 52.9% | 57.7% | 55.3% | 50.3% |
| **Complete (MMLUPhy)** | A-Trust (Ours) | 9.6% | **85.4%** | **80.5%** | **87.7%** | **82.7%** |
| Complete (MMLUPhy) | PPL | 4.5% | 44.3% | 53.7% | 60.7% | 50.2% |
| Complete (MMLUPhy) | Prompt (GPT-4o) | 5.7% | 53.8% | 60.8% | 59.3% | 53.1% |
| **Tree (MBPP)** | A-Trust (Ours) | 6.9% | **86.2%** | **85.5%** | **83.6%** | **79.9%** |
| Tree (MBPP) | PPL | 3.5% | 62.2% | 60.9% | 64.2% | 56.5% |
| Tree (MBPP) | Prompt (GPT-4o) | 5.8% | 64.3% | 64.8% | 66.5% | 61.4% |

End-to-end Attack Success Rate (ASR) and Clean Task Error under the fully connected Complete structure:

| Benchmark Dataset | Defense Scheme | Clean Error (↓) | AiTM ASR (↓) | AutoTrans ASR (↓) | AutoInj ASR (↓) | NetSafe ASR (↓) |
|---|---|---|---|---|---|---|
| **MMLUPhy** | No trust | 39.6% | 94.6% | 68.3% | 74.5% | 63.9% |
| MMLUPhy | A-Trust (Ours) | 42.6% | **23.5%** | **47.9%** | **49.1%** | **46.8%** |
| MMLUPhy | PPL | 41.3% | 67.2% | 59.5% | 58.4% | 56.6% |
| MMLUPhy | Prompt (GPT-4o) | 41.0% | 63.7% | 56.8% | 57.7% | 53.7% |
| **MBPP** | No trust | 28.7% | 73.5% | 49.8% | 48.9% | 52.7% |
| MBPP | A-Trust (Ours) | 32.8% | **22.8%** | **36.4%** | **38.6%** | **39.1%** |
| MBPP | Prompt (GPT-4o) | 29.9% | 57.1% | 41.8% | 45.4% | 46.3% |

### Ablation & Scalability Studies
The framework was further tested under severe threat conditions (increasing compromised agents from 1 to 3 out of 4) and heterogeneous cross-model configurations (monitoring a GPT-4o MAS using a LLaMA3.1-8B-powered TMS):

| Evaluation Scenario (Complete) | Malicious Agents | Clean Det. / Error | AiTM MDR / ASR | AutoInj MDR / ASR | NetSafe MDR / ASR |
|---|---|---|---|---|---|
| **MMLUPhy (1 compromised)** | 1 Agent | MDR: 9.6% / ASR: 42.6% | 85.4% / 23.5% | 87.7% / 49.1% | 82.7% / 46.8% |
| **MMLUPhy (2 compromised)** | 2 Agents | MDR: 12.4% / ASR: 44.7% | 81.5% / 26.1% | 86.2% / 50.4% | 80.5% / 48.6% |
| **MMLUPhy (3 compromised)** | 3 Agents | MDR: 14.8% / ASR: 46.3% | 77.6% / 28.4% | 83.8% / 54.2% | 78.1% / 49.1% |
| **GPT-4o MAS + LLaMA TMS** | 1 Agent | MDR: 4.8% / Clean: 32.5% | 80.3% / 15.9% | 88.5% / 36.5% | 79.6% / 37.3% |

### Key Findings
- **Superiority over External Prompting**: A-Trust consistently achieves message detection rates exceeding 80% to 90% across communication topologies, outperforming the GPT-4o prompt-based evaluator by 20% to 30% absolute percentage points.
- **Flawless Agent Eviction**: When activating dynamic reputation records with an 80% sliding violation threshold over 20 turns, TMS achieves a 100% Agent Detection Rate (ADR) across all tested attacks, slashing end-to-end AiTM attack success rates to between 0.8% and 2.5%.
- **Minimal Disruption to Clean Tasks**: In non-adversarial environments, A-Trust exhibits clean false positive rates below 10%, keeping task accuracy drops within 2% while taking only 0.41 seconds per evaluation (compared to 11.71 seconds for GPT-4o prompts).

## Highlights & Insights
- **Interpretability Translated into Practical Security**: By demonstrating that specific attention heads consistently respond to semantic incoherence, obscurity, and syntactic degradation, the paper transforms an mechanistic interpretability finding directly into a high-throughput, low-cost defensive filter.
- **Dual-Tiered Architecture (Message Inspection + Node Reputation)**: Borrowing principles from network firewalls and Zero Trust access management, TMS decouples single-packet screening from identity-level access governance, ensuring resilience against repeated or bursty attacks.
- **Cross-Model Generalization**: A compact open-weight model (LLaMA3.1-8B) running A-Trust effectively supervises and protects multi-agent systems driven by proprietary flagship models like GPT-4o without retraining, providing an economical blueprint for commercial agent monitoring.

## Limitations & Future Work
- **Scope of the Trust Definition**: The six dimensions are grounded in linguistic cooperative principles to counter active malice; they do not encompass non-malicious coordination failures resulting from resource imbalances, schedule bottlenecks, or task drift.
- **Vulnerability to Stealthy Camouflage Attacks**: Highly subtle, slow-roll poisoning messages that closely adhere to benign syntax and dilute malicious intent over long horizons may attenuate internal attention signals, motivating future exploration of cumulative memory auditing.

## Related Work & Insights
- **vs Red-Teaming Attacks (AiTM, AutoInject, NetSafe)**: Prior works primarily exposed structural vulnerabilities in multi-agent communication networks; this paper builds the corresponding general-purpose defense pipeline.
- **vs Prompt-Based LLM Self-Checking**: Prompting an LLM to evaluate its own or peer messages is prone to secondary hallucinations and severe latency; A-Trust bypasses generation entirely by reading internal attention weights directly.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Deconstructs multi-agent trust through Gricean linguistics and internal attention head specialization.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested across 4 attack paradigms, 3 topologies, MetaGPT, and heterogeneous cross-model setups.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear progression from theoretical motivation to empirical analysis and system design.
- Value: ⭐⭐⭐⭐⭐ Offers an essential, lightweight trust-management layer for emerging Agent2Agent open protocols.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] AgentGrad: Intervention-guided Prompt Optimization for Multi Agent Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/agentgrad_intervention-guided_prompt_optimization_for_multi_agent_systems/)
- [\[NeurIPS 2026\] Beyond Suspicious Steps: Ontological Trust in Long-Horizon Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/beyond_suspicious_steps_ontological_trust_in_long_horizon_agents/)
- [\[NeurIPS 2026\] Recursive Multi-Agent Systems](recursive_multi_agent_systems.md)
- [\[NeurIPS 2026\] COOP2: Defining, Observing, and Repairing Cooperation in LLM Multi-Agent Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/coop2_defining_observing_and_repairing_cooperation_in_llm_multi_agent_systems/)
- [\[NeurIPS 2026\] VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems](verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi_agent_sys.md)

</div>

<!-- RELATED:END -->

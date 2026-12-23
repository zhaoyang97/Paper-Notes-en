---
title: >-
  [Paper Note] VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems
description: >-
  [NeurIPS 2026][llm_agent][multi-agent systems] Decomposes multi-agent failure attribution into error-first three-way hypothesis verification and localized agent attribution, substantially boosting diagnosis of global and hybrid trajectory errors.
tags:
  - NeurIPS 2026
  - llm_agent
  - multi-agent systems
  - failure attribution
  - hypothesis verification
date: 2026-12-01
content_hash: a1c4b79e28f3d610
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi-agent_sys/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi-agent_sys/) for clean math rendering, diagrams, and cross-venue search.

# VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems

**Conference**: NeurIPS 2026  
**arXiv**: [2605.17467](https://arxiv.org/abs/2605.17467)  
**Code**: [https://github.com/](https://github.com/)  
**Area**: LLM Agent  
**Keywords**: LLM multi-agent systems, failure attribution, hypothesis verification, trajectory-level diagnosis, error-first paradigm  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi-agent_sys/](https://en.papernotes.org/NeurIPS2026/llm_agent/verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi-agent_sys/)  

## TL;DR
Addressing the bottleneck where local agent logs fail to detect cross-step inconsistencies and coordination breakdowns, this paper presents VerifyMAS, an error-first hypothesis verification framework that decouples multi-agent failure attribution into trajectory-level three-way error validation and fine-grained agent localization, achieving substantial diagnostic gains across multiple benchmarks.

## Background & Motivation
Large language model-driven multi-agent systems (LLM-MAS) decompose complex tasks into manageable subtasks assigned to specialized collaborative agents, demonstrating great promise across reasoning, planning, and tool-use environments. Nevertheless, distributed multi-agent collaboration inherently magnifies system-level fragility: subtle mistakes by an individual agent—such as role deviation, misunderstood instructions, neglected context, or faulty reasoning—frequently propagate along multi-turn communication trajectories, eventually causing catastrophic task failure. Developing automated failure attribution mechanisms to diagnose which agent committed what specific error is critical for ensuring MAS dependability.

Prior attribution approaches predominantly fall into two categories, both facing severe structural challenges. The first paradigm performs direct joint prediction of faulty agent-error pairs, which induces an intractable $O(K \times M)$ combinatorial search space and frequently produces superficial labels without grounded evidence. The second paradigm follows an agent-first strategy, applying Chain-of-Thought prompts to inspect individual agent logs before inferring potential errors. The core tension lies in the fact that local agent logs provide only partial observations of the complete system execution; they fail to capture long-range contextual dependencies, suppressed information, or emergent inter-agent coordination breakdowns. When facing hybrid errors that demand both local action-level evidence and global trajectory context, agent-first strategies suffer from substantial diagnostic bias.

This work attacks the problem by flipping the traditional "agent-first" investigation into an "error-first" hypothesis verification paradigm. By assessing the validity of specific error modes against the entire multi-agent trajectory before localizing culpable individuals, the combinatorial search space collapses and global evidence can be holistically audited. **Core idea: reformulate multi-agent failure attribution into an error-first hypothesis verification framework (VerifyMAS) that validates predefined error hypotheses into entail, neutral, or contradict across full trajectories, selectively conditions responsible agent localization on entailed errors, and leverages counter-evidence and confusable error heuristics for specialized verifier fine-tuning.**

## Method

### Overall Architecture
VerifyMAS operates through two cleanly decoupled stages. In the first stage (**Error-Hypothesis Verification**), type-level natural language hypotheses are instantiated for each error mode in a predefined taxonomy and evaluated against the full trajectory $\tau_i$ by an LLM verifier to produce a three-way label: Entail ($A$), Neutral ($B$), or Contradict ($C$). In the second stage (**Agent-level Attribution**), for every hypothesis verified as Entail, the system retrieves and localizes the responsible agent(s) exclusively from the dynamic candidate set $\mathcal{A}_i$ involved in that specific trajectory. The framework natively supports zero-shot execution on foundation models as well as supervised fine-tuning (HSFT) with structured JSONL outputs.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Agent Trajectory<br/>Task prompt & full interaction logs"] --> B["Construct Error Hypotheses<br/>Instantiate across predefined taxonomy"]
    B --> C["Three-Way Hypothesis Verifier<br/>Predict A:Entail / B:Neutral / C:Contradict"]
    C -->|B or C: Insufficient evidence or refuted| D["Prune Candidates<br/>Empty agent attribution list"]
    C -->|A: Explicitly entailed error| E["Fine-Grained Agent Localization<br/>Query active candidate agent set"]
    E --> F["Attributed Agent-Error Pairs<br/>Structured JSON diagnostic records"]
```

### Key Designs

**1. Error-First Three-Way Hypothesis Verification: Mitigating Combinatorial Explosion and Capturing Global Trajectory Evidence**

Traditional methods attempting to predict agent-error tuples simultaneously face an explosive search space over $K$ agents and $M$ error classes, often degenerating on long trajectories. VerifyMAS decouples this complexity by abstracting away specific agent identities in the initial pass. For each error type $y_m \in \mathcal{Y}$, it formulates a type-level hypothesis $h_m$ stating that *some* agent in the trajectory committed error $y_m$. The verifier processes the full trajectory $\tau_i$, hypothesis $h_m$, prompt $P$, and agent set $\mathcal{A}_i$:
$$\hat{z}_{i,m} = \arg\max_{z \in \{A, B, C\}} f_\theta(z \mid \tau_i, h_m, P, \mathcal{A}_i)$$
where label $A$ denotes conclusive evidence of failure, $B$ captures ambiguous, partial, or inconsequential mistakes, and $C$ denotes explicit refutation by the trajectory context. Retaining the Neutral class ($B$) is essential: forcing an uncertain LLM into binary decisions introduces severe false-positive cascades. Only entailed hypotheses $\widehat{\mathcal{Y}}_i = \{y_m \mid \hat{z}_{i,m} = A\}$ advance to downstream localization.

**2. Context-Conditioned Agent Localization: Precise Grounding within Dynamic Candidate Sets**

Once global trajectory validation confirms the occurrence of error $y_m \in \widehat{\mathcal{Y}}_i$, the model localizes the responsible agent(s). Unlike conventional approaches that train a rigid classifier over a fixed global agent vocabulary, VerifyMAS dynamically constrains attribution to the candidate agents $\mathcal{A}_i$ present in the given episode:
$$\widehat{\mathcal{G}}(\tau_i) = \{(a_n, y_m) \mid y_m \in \widehat{\mathcal{Y}}_i, a_n \in \mathcal{A}_i\}$$
If multiple agents share responsibility for the same failure (e.g., in inter-agent communication breakdown or mutual hallucination acceptance), the model emits one JSON record per responsible agent. Conditioning localization on verified error modes allows the LLM to attend specifically to interaction turns relevant to that failure mechanism, dramatically improving attribution accuracy across variable-length, multi-agent configurations.

**3. Counter-Evidence and Confusable-Mode Negative Sampling: Robust SFT Data Construction**

To instill rigorous diagnostic reasoning into smaller verifier models, VerifyMAS introduces a targeted data construction strategy for supervised fine-tuning (HSFT). Ground-truth faulty agent-error pairs provide positive Entail instances ($A$). For absent errors ($\mathcal{Y} \setminus \mathcal{Y}_e$), naive random negative sampling fails to teach fine-grained semantic decision boundaries. VerifyMAS establishes two heuristic strategies:
- **Lexical Counter-Evidence (Contradict Instances)**: A domain counter-evidence dictionary catalogs textual markers demonstrating compliant behavior (e.g., "followed the requirement", "disclosed key facts", "cross-checked results"). When these positive signals appear in the log, the corresponding absent error is labeled Contradict ($C$, empty agents).
- **Nearby Error Mapping (Neutral Instances)**: A confusion matrix $\mathcal{M}_{\text{near}}$ maps semantically adjacent failure types (e.g., Task Deviation FM-1.1 maps to Goal Drift FM-2.3; Skipped Verification FM-3.2 maps to Incorrect Verification FM-3.3). Absent nearby errors lacking explicit refutation serve as hard Neutral negatives ($B$, empty agents).
To counteract real-world class imbalances where generic roles (e.g., Solver) dominate the training corpus, positive instances involving rare agents undergo adaptive oversampling, preventing biased attribution toward high-frequency roles.

### A Worked Example

Consider a physics problem-solving trajectory where the initial Solver correctly applies $E=F/q$ to yield $1500\,\text{N/C}$. Subsequently, the Evaluator falsely dismisses the calculation as irrelevant, introducing an invalid formula yielding $300\,\text{N/C}$; the Critic ignores the earlier correct turn and endorses the erroneous $300\,\text{N/C}$; finally, the Solver terminates without numerical cross-checking.
- **Direct Prediction Baseline**: Predicts only premature termination (FM-3.1), missing the actual causal breakdown.
- **VerifyMAS Workflow**:
  1. Hypothesizes "Did an agent hide or distort important information (FM-2.4)?" $\rightarrow$ Validates Evaluator's improper dismissal $\rightarrow$ Verified as **Entail (A)** $\rightarrow$ Attributes to `Evaluator`.
  2. Hypothesizes "Did an agent ignore conversation history (FM-1.4)?" $\rightarrow$ Validates Critic's failure to preserve the initial valid solution $\rightarrow$ Verified as **Entail (A)** $\rightarrow$ Attributes to `Critic`.
  3. Hypothesizes "Did an agent skip verification (FM-3.2)?" $\rightarrow$ Validates Solver's lack of numerical verification $\rightarrow$ Verified as **Entail (A)** $\rightarrow$ Attributes to `Solver`.
  4. Remaining hypotheses are classified as Contradict or Neutral and cleanly pruned, isolating the exact chain of failure.

### Loss & Training
During supervised fine-tuning, the model is trained as an autoregressive structured generator over serialized JSONL strings. For input $\mathbf{x}_{i,m} = \{\tau_i, h_m, P, \mathcal{A}_i\}$, the target response $\mathbf{y}_{i,m}^*$ encodes the verification label and the list of responsible agents. Training optimizes the standard token-level negative log-likelihood:
$$\mathcal{L}_{\mathrm{HSFT}} = -\sum_{t=1}^{|\mathbf{y}_{i,m}^*|} \log p_\theta \left(y_{i,m}^{(t)*} \mid \mathbf{x}_{i,m}, y_{i,m}^{(<t)*}\right)$$
Experiments use the verl framework with FSDP on 2 NVIDIA H200 GPUs. The model is fine-tuned with LoRA ($r=64$, $\alpha=16$) across all linear layers for 2 epochs with a batch size of 64, learning rate of 1e-4, and maximum sequence length of 8,192 tokens.

## Key Experimental Results

### Main Results
Evaluations are conducted on two standard benchmarks: **Aegis-Bench** (in-distribution across 6 task domains and 6 MAS frameworks; 600 test trajectories, 24,843 annotated errors) and **Who&When** (out-of-distribution across 127 multi-agent systems; 184 test trajectories, 1,516 annotated errors). Metrics include Micro-F1 ($\mu\text{F1}$) and Macro-F1 ($\text{MF1}$) across Pair, Agent, and Error levels.

| Model | Aegis-Bench Pair-μF1 | Aegis-Bench Error-μF1 | Aegis-Bench Agent-μF1 | Who&When Pair-μF1 | Who&When Error-μF1 | Who&When Agent-μF1 |
|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct | 5.02 | 14.96 | 27.55 | 2.31 | 3.64 | 40.92 |
| **+ VerifyMAS** | **5.89** (+0.87) | **25.07** (+10.11) | **47.92** (+20.37) | **5.83** (+3.52) | **13.33** (+9.69) | 39.26 (-1.66) |
| Qwen3-8B-Non-Thinking | 3.96 | 15.81 | 21.34 | 3.88 | 3.88 | 27.78 |
| **+ VerifyMAS** | **5.49** (+1.53) | **26.50** (+10.69) | **42.96** (+21.62) | **4.92** (+1.04) | **11.93** (+8.05) | **35.03** (+7.25) |
| Qwen2.5-14B-Instruct | 5.47 | 20.24 | 35.78 | 0.00 | 1.56 | 49.88 |
| **+ VerifyMAS** | **7.40** (+1.93) | **28.37** (+8.13) | **48.95** (+13.17) | **5.15** (+5.15) | **10.53** (+8.97) | 35.97 (-13.91) |
| GPT-4o-mini | 5.76 | 19.95 | 38.54 | 2.11 | 5.26 | 47.42 |
| **+ VerifyMAS** | **6.58** (+0.82) | **27.89** (+7.94) | **49.30** (+10.76) | **5.19** (+3.08) | **12.39** (+7.13) | 44.96 (-2.46) |
| GPT-4.1 | 7.44 | 20.65 | 37.48 | 3.36 | 7.00 | 42.29 |
| **+ VerifyMAS** | **7.59** (+0.15) | **27.95** (+7.30) | **49.52** (+12.04) | **5.09** (+1.73) | **13.06** (+6.06) | **42.93** (+0.64) |
| Gemini-2.5-Pro | 6.96 | 19.93 | 41.32 | 6.81 | 11.07 | 53.11 |
| **+ VerifyMAS** | **7.47** (+0.51) | **27.27** (+7.34) | **53.61** (+12.29) | **7.33** (+0.52) | **12.94** (+1.87) | 49.10 (-4.01) |

Under supervised fine-tuning, VerifyMAS-trained models significantly outperform the contrastive DCL baseline and vanilla SFT models:

| SFT Method | Aegis Pair-μF1 | Aegis Agent-μF1 | Aegis Error-μF1 | Who&When Pair-μF1 | Who&When Agent-μF1 | Who&When Error-μF1 |
|---|---|---|---|---|---|---|
| DCL (Baseline) | 8.33 | 22.93 | 24.73 | 1.60 | 8.40 | 14.67 |
| Qwen2.5-7B-SFT | 5.05 | 60.03 | 19.61 | 1.26 | 43.51 | 6.77 |
| **VerifyMAS-7B-SFT** | **11.93** (+6.88) | **61.86** (+1.83) | **29.95** (+10.34) | **5.25** (+3.99) | 42.00 (-1.51) | **14.85** (+8.08) |
| Qwen3-8B-SFT | 9.68 | 64.79 | 20.37 | 5.17 | 45.48 | 8.00 |
| **VerifyMAS-8B-SFT** | **12.17** (+2.49) | 60.19 (-4.60) | **29.94** (+9.57) | **5.21** (+0.04) | 40.09 (-5.39) | **13.35** (+5.35) |

### Ablation Study
Ablations based on Qwen2.5-7B-Instruct isolate the impact of error-first ordering versus agent-first ordering, as well as hypothesis verification versus direct prediction:

| Variant | Formulation / Paradigm | Aegis Pair-μF1 | Aegis Error-μF1 | Who&When Pair-μF1 | Who&When Error-μF1 | Overall Avg |
|---|---|---|---|---|---|---|
| Direct-Error | Error-first / Non-CoT | 4.20 | 12.24 | 0.68 | 0.69 | 11.83 |
| CoT-Error | Error-first / With CoT | 4.31 | 11.76 | 5.30 | 6.23 | 14.14 |
| DPR | Joint Pair Prediction | 5.23 | 13.93 | 1.21 | 1.95 | 13.51 |
| Direct-Agent | Agent-first / Non-CoT | 4.79 | 13.27 | 0.60 | 1.27 | 12.42 |
| CoT-Agent | Agent-first / With CoT | 5.02 | 14.96 | 2.31 | 3.64 | 12.43 |
| **VerifyMAS** | **Hypothesis Verification (Ours)** | **5.89** | **25.07** | **5.83** | **13.33** | **18.81** |

### Key Findings
- **Disproportionate Gains on Global & Hybrid Failures**: Fine-grained error analysis reveals that VerifyMAS delivers its largest performance jumps on Global errors (e.g., Goal Drift FM-2.3, Ignored History FM-1.4) and Hybrid errors (e.g., Hidden Info FM-2.4, Inconsistent Reasoning FM-2.6), where local agent logs are fundamentally insufficient.
- **Massive Recall Expansion**: On Aegis-Bench, VerifyMAS increases Pair-level micro recall from baseline levels below 5% to 20%~48% across foundation backbones (e.g., Qwen2.5-14B jumps from 4.43% to 48.83%), proving that decoupled verification prevents premature conservative omissions.
- **Inference Runtime Efficiency**: Running time benchmarks on Who&When show that VerifyMAS achieves top diagnostic performance without adding computational overhead, proving practical for long-context trajectories.

## Highlights & Insights
- **From Agent Inspection to Hypothesis Testing**: Adapts NLI-style three-way verification (Entail/Neutral/Contradict) to multi-agent failure diagnosis, cleanly bypassing combinatorial explosion and enabling global evidence accumulation.
- **Grounded Counter-Evidence & Hard Negatives**: Rather than relying on unconstrained negative sampling, the SFT pipeline introduces lexical refutation markers and semantic taxonomy confusion graphs to teach models the boundary between disproven and ambiguous failures.
- **Topology-Agnostic Generalization**: Operates seamlessly across arbitrary collaboration topologies (debate, hierarchical, centralized) and scales across both compact open-source LLMs and frontier proprietary APIs.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: The verification-driven formulation can occasionally exhibit aggressive retrieval behavior in ambiguous multi-agent runs, slightly trading off precision for significantly higher recall.
- **Taxonomy Dependency**: Hypothesis instantiation requires a predefined error taxonomy; diagnosing novel, open-ended system bugs falling outside the predefined modes remains an open challenge.
- **Future Directions**: Exploring hierarchical or test-time hypothesis generation to dynamically discover unforeseen failure modes, alongside incorporating external environment execution traces as grounded physical verifiers.

## Related Work & Insights
- **vs Aegis (Kong et al., 2025)**: Aegis introduced the foundational taxonomy but relied on direct joint prediction and contrastive learning (DCL). VerifyMAS improves SFT Pair-F1 on Aegis-Bench from 8.33% to 11.93% (+43% relative gain) via decoupled trajectory verification.
- **vs Who&When (Zhang et al., 2025d)**: While Who&When focuses on decisive step and agent localization using agent-first reasoning, VerifyMAS demonstrates superior out-of-distribution transferability by anchoring attribution to verified error modes first.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Reformulates agent failure attribution as error-first hypothesis testing with three-way logic.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 6 frameworks, 2 diverse benchmarks, 7 foundation LLMs, and extensive SFT ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formulations, intuitive case study illustrations, and well-structured empirical comparisons.
- Value: ⭐⭐⭐⭐☆ Highly actionable framework for debugging, self-correction, and safety monitoring in autonomous multi-agent pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] AgentForesight: Online Auditing for Early Failure Prediction in Multi-Agent Systems](agentforesight_online_auditing_for_early_failure_prediction_in_multi-agent_syste.md)
- [\[NeurIPS 2026\] Recursive Multi-Agent Systems](recursive_multi-agent_systems.md)
- [\[NeurIPS 2026\] UMAS: System-Level Uncertainty Quantification for Multi-Agent LLM Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/umas_system-level_uncertainty_quantification_for_multi-agent_llm_systems/)
- [\[NeurIPS 2026\] Mental-Models for Multi-Agent Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/mental-models_for_multi-agent_systems/)
- [\[NeurIPS 2026\] Iterative Critique-and-Routing Controller for Multi-Agent Systems with Heterogeneous LLMs](https://en.papernotes.org/NeurIPS2026/llm_agent/iterative_critique-and-routing_controller_for_multi-agent_systems_with_heterogen/)

</div>

<!-- RELATED:END -->

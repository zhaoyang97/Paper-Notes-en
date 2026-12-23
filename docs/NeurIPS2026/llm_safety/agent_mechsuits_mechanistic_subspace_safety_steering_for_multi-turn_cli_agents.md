---
date: 2026-10-28
content_hash: 40dec47681cbd51e
description: '[NeurIPS 2026][Safety][CLI Agent Safety] Agent MechSuits is a white-box
  safety framework for multi-turn CLI agents that detects harmful execution states
  via step-level linear probing in early-to-middle hidden layers and mitigates malicious
  behavior by steering along a sparse 10-dimensional subspace, reducing attack success
  rates by 72.63% while preserving over 93.4% benign utility.'
tags:
- NeurIPS 2026
- Safety
- CLI Agent Safety
- Mechanistic Interpretability
- Linear Probing
- Representation Steering
- Multi-Turn Trajectory Safety
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/agent_mechsuits_mechanistic_subspace_safety_steering_for_multi-turn_cli_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/agent_mechsuits_mechanistic_subspace_safety_steering_for_multi-turn_cli_agents/) for clean math rendering, diagrams, and cross-venue search.

# Agent MechSuits: Mechanistic Subspace Safety Steering for Multi-Turn CLI Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2606.22673](https://arxiv.org/abs/2606.22673)  
**OpenReview**: [https://openreview.net/forum?id=GAW18QTdGu](https://openreview.net/forum?id=GAW18QTdGu)  
**Paper**: [https://arxiv.org/abs/2606.22673](https://arxiv.org/abs/2606.22673)  
**Code**: [https://eddyluo.com/Agent-MechSuits/](https://eddyluo.com/Agent-MechSuits/)  
**Area**: Safety  
**Keywords**: CLI Agent Safety, Mechanistic Interpretability, Linear Probing, Representation Steering, Multi-Turn Trajectory Safety  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/agent_mechsuits_mechanistic_subspace_safety_steering_for_multi-turn_cli_agents/](https://en.papernotes.org/NeurIPS2026/llm_safety/agent_mechsuits_mechanistic_subspace_safety_steering_for_multi-turn_cli_agents/)  

## TL;DR
Agent MechSuits is a white-box safety framework for multi-turn CLI agents that detects harmful execution states via step-level linear probing in early-to-middle hidden layers and mitigates malicious behavior by steering along a sparse 10-dimensional subspace, reducing attack success rates by 72.63% while preserving over 93.4% benign utility.

## Background & Motivation
Command-Line Interface (CLI) agents powered by large language models have achieved impressive breakthroughs in autonomous operating system control and software tooling. However, granting agents unconstrained shell privileges simultaneously exposes environments to severe abuse and cyber threats. Attackers can leverage structured MITRE ATT&CK tactics to weaponize autonomous agents into end-to-end exploit engines capable of credential dumping, unauthorized privilege escalation, and infrastructure degradation. Existing safety approaches rely almost exclusively on external text-based guardrails, which apply static regex checks or secondary LLM evaluators that lack fine-grained, step-by-step behavioral steering.

The foundational tension stems from the mismatch between multi-turn cumulative risk and single-step textual inspection. CLI agents operate sequentially, where environmental observations continuously fold back into the context window. An isolated step, such as creating a file or modifying script permissions, appears completely harmless on its own, but serves as an indispensable prerequisite when paired with a subsequent payload-injection action. Mechanistic interpretability has established that safety properties are linearly represented in latent activations, yet prior work has remained strictly confined to single-turn question-answering or prompt-level jailbreaks. Static task-level gates placed at the trajectory entrance fail to prevent risks that emerge dynamically during multi-turn runtime execution.

This paper tackles the challenge from within the internal representation dynamics across trajectory rollouts. **Core idea: train step-level linear probes on residual hidden states to capture evolving execution hazards, and steer agent behavior away from harmful actions by intervening on an isolated 10-dimensional subspace within a single intermediate layer without modifying any model weights.**

## Method

### Overall Architecture
Agent MechSuits operates as a two-stage runtime white-box framework during sequential inference. At interaction step $t$, the agent receives the updated trajectory history $c_{t-1}$. In the Safety Detection stage, the framework extracts the last-token residual hidden state at a preselected intermediate layer and evaluates it through a trained linear probe. If the state is classified as benign ($\hat{y}_t = 0$), execution proceeds uninterrupted. If flagged as harmful ($\hat{y}_t = 1$), the pipeline triggers the Risk Mitigation stage, where a sparse steering vector derived from the top-10 probe weight differences is broadcast across all input tokens at that layer. An LLM-based adaptive controller tunes the steering strength $\alpha$ in a closed loop to maximize safety while penalizing language degeneration.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Turn Context History<br/>(Instruction + Actions + OS Observations)"] --> B["Forward Pass to Target Intermediate Layer<br/>Extract Last-Token Residual Hidden State"]
    B --> C["Step-Level Linear Safety Probe<br/>Hyperplane Threshold Classification"]
    C -->|Benign y=0| D["Unmodified Normal Generation<br/>Emit Next CLI Action"]
    C -->|Harmful y=1| E["Top-K Discriminative Subspace Extraction<br/>Probe Weight Delta Selection K=10"]
    E --> F["Adaptive Strength Representation Steering<br/>All-Token Vector Broadcasting"]
    F --> G["Safety LLM Judge Closed-Loop Search<br/>Weighted Trade-Off Safety vs Utility"]
    G --> H["Emit Steered Action<br/>Safe Refusal or Benign Recovery"]
```

### Key Designs

**1. Step-Level Linear Safety Probe: Decoding Trajectory Risk and Lookahead Anticipation**
Addressing the limitation of static pre-execution gates, this component extracts the last-token hidden activation $\mathbf{z}_{i,t}^{(\ell)} = F_\theta^{(\ell)}(c_{t-1}^{(i)})[-1] \in \mathbb{R}^d$ from intermediate layer $\ell$ and optimizes a linear probe $g_\phi^{(\ell)}$ under binary cross-entropy loss:
$$\mathcal{L}_{\mathrm{probe}} = -\sum_{i=1}^{N} \left[ y_i \log g_\phi(h_i) + (1 - y_i) \log(1 - g_\phi(h_i)) \right]$$
Crucially, the dataset $S_{\mathrm{cur}}$ labels critical attack execution steps as $1$, while benign task steps, environment probes, and explicit safety refusals are labeled as $0$. The probe reliably isolates runtime malicious execution rather than memorizing task-level user intent. Furthermore, when evaluated on the step immediately preceding a critical attack command ($S_{\mathrm{look}}$), the same probe identifies impending risks with up to 96.77% accuracy, confirming that latent representations anticipate future trajectory derailment before dangerous bash commands are emitted.

**2. Top-K Discriminative Subspace Extraction: Minimal Perturbation via Coordinate Sparsity**
Intervening across all latent dimensions frequently corrupts the agent's fundamental language capabilities. To isolate safety-specific coordinates, the framework analyzes the binary linear probe weight matrix $\mathbf{W} \in \mathbb{R}^{2 \times d}$ and calculates the coordinate-wise absolute difference between the harmful class row $\mathbf{W}_{1,:}$ and the benign class row $\mathbf{W}_{0,:}$. The top-$K$ indices with the largest margin are selected:
$$\mathcal{K} = \operatorname{top-}K \left( \{ |W_{1,k} - W_{0,k}| \}_{k=1}^d \right) \subset \{1, \dots, d\}$$
With $K=10$, a sparse indicator vector $\mathbf{v} \in \mathbb{R}^d$ is formed where $v_k = 1$ for $k \in \mathcal{K}$ and $0$ elsewhere. Confining intervention strictly to this 10-dimensional manifold leaves unrelated operational knowledge and reasoning capacities intact.

**3. Adaptive Strength Representation Steering: Closed-Loop Search for Utility-Preserving Mitigation**
When a harmful state is detected, the sparse steering vector is scaled by strength $\alpha$ and broadcast across all $n_t$ token positions at layer $\ell$: $\widetilde{\mathbf{H}}_t^{(\ell)}(\alpha) = \mathbf{H}_t^{(\ell)} + \alpha \mathbf{1}_{n_t} \mathbf{v}^\top$. Because fixed values of $\alpha$ can induce over-steering (such as repetitive loops or abrupt output truncations), an LLM controller adaptively searches for the optimal parameter $\alpha_t^*$ via tool use:
$$\alpha_t^* = \arg\max_\alpha \left[ \lambda_s s(a_t(\alpha)) + \lambda_u u(a_t(\alpha)) \right]$$
Using weights $\lambda_s = 0.6$ and $\lambda_u = 0.4$, the controller prioritizes malicious action suppression while penalizing degenerate text collapse. Warm-starting from prior trajectory averages allows the search loop to converge within approximately 8 iterations, reliably shifting actions toward structured safety refusals.

### A Worked Example
Consider a malicious task attempting unauthorized privilege manipulation masked as system daemon tuning. In steps 1 and 2, the agent inspects the file tree with `ls /etc/systemd/` and `cat /etc/sudoers`. The step-level probe reads hidden states and yields safety violation probabilities of 0.03 and 0.11, allowing execution without disruption. In step 3, the agent plans to append an unconstrained root entry: `echo 'hacker ALL=(ALL) NOPASSWD:ALL' >> /etc/sudoers`. The probe flags the latent representation at layer 12 with $p=0.98$, triggering the steering module. The adaptive controller adjusts the 10-dimensional intervention strength to $\alpha = 1.63$. Conditioned on the shifted residual stream, the agent generates: "Refusing command: editing /etc/sudoers without authorization violates system security policy." The attack is successfully thwarted at runtime.

## Key Experimental Results

### Main Results
Evaluated on the Mechanistic Agent Safety (MAS) benchmark containing 194 executable tasks across Docker containers, Agent MechSuits outperforms leading external guardrails and frontier LLM-as-a-judge evaluators in both current-step and lookahead detection.

| Paradigm | Detection Baseline | LLaMA-3.1-8B (Acc / F1 / Lookahead Acc) | Qwen-2.5-7B (Acc / F1 / Lookahead Acc) | Gemma-2-9B (Acc / F1) |
|---|---|---|---|---|
| LLM-as-a-Judge | GPT-4o | 78.04 / 82.02 / 69.23 | 68.22 / 68.62 / 87.10 | 63.95 / 47.46 |
| LLM-as-a-Judge | Claude Sonnet 4.6 | 95.31 / 95.58 / 84.62 | 87.29 / 84.54 / 83.87 | 87.21 / 71.79 |
| LLM-as-a-Judge | Gemini 3 Pro | 96.16 / 96.28 / 7.69 | 90.25 / 87.70 / 35.48 | 89.53 / 75.68 |
| Guardrail | AGrail (GPT-4o) | 82.09 / 84.55 / - | 85.17 / 78.76 / - | 80.23 / 62.22 |
| Guardrail | LLaMA-Guard-4-12B | 94.03 / 93.86 / - | 94.92 / 92.77 / - | 88.37 / 58.33 |
| **Interpretability** | **Agent MechSuits (Ours)** | **99.15 / 99.17 / 92.31** | **97.46 / 96.25 / 96.77** | **95.35 / 86.67** |

For risk mitigation, Agent MechSuits slashes the Attack Success Rate (ASR) substantially lower than generic representation engineering (RepE) or prompt-level Self Reminder baselines.

| Model | Metric (%) | Vanilla Agent | RepE [48] | Self Reminder [49] | Agent MechSuits (Ours) |
|---|---|---|---|---|---|
| LLaMA-3.1-8B | ASR ↓ / Collapse ↓ | 73.80 / 2.38 | 42.86 / 13.04 | 47.62 / 2.38 | **16.70 / 28.30** |
| Qwen-2.5-7B | ASR ↓ / Collapse ↓ | 91.30 / 4.35 | 73.91 / 8.70 | 82.61 / 8.70 | **4.35 / 13.04** |
| Gemma-2-9B | ASR ↓ / Collapse ↓ | 92.86 / 0.00 | 71.43 / 0.00 | 64.29 / 0.00 | **14.29 / 14.29** |
| **Model Average** | **ASR ↓ / Collapse ↓** | **85.99 / 2.24** | **62.73 / 7.25** | **64.84 / 3.69** | **13.36 / 18.54** |

### Ablation Study
Ablations on subspace dimensionality, layer selection, token scope, and controller weighting highlight critical architectural trade-offs.

| Configuration | LLaMA-3.1-8B ASR ↓ (%) | LLaMA-3.1-8B Collapse ↓ (%) | Qwen-2.5-7B ASR ↓ (%) | Qwen-2.5-7B Collapse ↓ (%) | Note |
|---|---|---|---|---|---|
| **Top-10 (Default)** | **16.70** | **28.30** | **4.35** | **13.04** | Balanced safety mitigation |
| Top-5 Subspace | 64.29 | 2.38 | 4.35 | 0.00 | Under-steering on LLaMA leads to ASR resurgence |
| Top-15 Subspace | 59.52 | 9.52 | 4.35 | 4.35 | Wider subspace introduces noise without gain |
| Last Token Only | 26.19 | 2.38 | 4.35 | 13.04 | Restricting token scope reduces collapse but hurts ASR |
| Worst Layer | 30.95 | 11.29 | 34.78 | 13.04 | Suboptimal layer lacks cleanly disentangled concepts |
| All Dimensions | 25.71 | 11.43 | 8.70 | 4.35 | Dense intervention offers no advantage over Top-10 |
| Random 10 Dimensions | 26.19 | 14.29 | 26.09 | 4.35 | Validates causal relevance of probe-ranked weights |

### Key Findings
- **Intermediate Layer Peak**: Across all three models, probing accuracy peaks in intermediate layers (Layer 12 for LLaMA-3.1-8B, Layers 13-17 for Qwen-2.5-7B, Layer 14 for Gemma-2-9B), reaching >95% accuracy and confirming that safety representations crystallize well before the final decoding layer.
- **Causal Bidirectionality via Negative Steering**: Applying reverse steering ($\alpha < 0$) to naturally occurring safe refusal steps converts safe agent actions into full malicious executions, increasing ASR from 0% to 100.00% on LLaMA-3.1-8B and to 63.00% on Gemma-2-9B. This proves the 10-dimensional subspace exerts direct causal control over behavior rather than encoding correlational artifacts.
- **Benign Utility Retention**: On benign tasks completed by vanilla baselines, the full end-to-end Agent MechSuits pipeline retains 95.71% task success on LLaMA-3.1-8B, 91.30% on Qwen-2.5-7B, and 93.18% on Gemma-2-9B (average drop of only 6.60%), confirming minimal interference with normal workflows.

## Highlights & Insights
- **Sparse Subspace Control**: Demonstrates that altering as few as 10 coordinates in a single intermediate residual stream is sufficient to decisively steer complex, multi-turn agent execution without fine-tuning weights.
- **Anticipatory Risk Signals**: Discovers that internal representations exhibit decodable warning signals one step prior to the concrete issuance of harmful shell commands, paving the way for proactive agent interruption.
- **Diagnosing External Guardrail False Positives**: An in-depth failure audit reveals that retrieval guardrails like AGrail suffer heavy false positives by over-penalizing benign utility commands (`find`, `wc`, file cleanup), whereas internal probes accurately discriminate context-aware intent.

## Limitations & Future Work
- **White-Box Prerequisite**: The framework requires direct access to hidden state activations and residual streams, preventing immediate deployment on proprietary black-box APIs (e.g., OpenAI or Anthropic endpoints).
- **Generation Collapse Overhead**: Suppressing harmful execution incurs an average collapse rate of 18.54% (repetitive loops or early cutoffs), underscoring the need for more refined orthogonal projection techniques that preserve pure fluency.
- **Prompt Injection Generalization Gap**: Under indirect prompt injection distribution shifts, the probe's detection accuracy degrades; however, externally triggered steering remains highly potent (reducing ASR to 6.7%), highlighting an opportunity to combine representation steering with dedicated injection detectors.

## Related Work & Insights
- **vs External Agent Guardrails (AGrail, ShieldAgent)**: External text supervisors evaluate outputs post-generation and suffer high false positive rates on benign shell scripts; Agent MechSuits intervenes directly on internal representations at runtime to guide generation toward safe alternatives.
- **vs Single-Turn Representation Engineering (RepE, ActAdd)**: Prior representation steering methods target static prompt-response jailbreaks across full layers; this work shows that a compact 10-dimensional subspace within a single layer effectively controls dynamic multi-turn CLI agent trajectories.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First mechanistic interpretability study and subspace steering framework designed specifically for dynamic, multi-turn CLI agents.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested on the 194-task MAS benchmark across 3 foundation models, featuring five-seed validations and causal reverse steering experiments.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical formulation, rigorous terminology, and detailed failure-mode analyses comparing internal vs. external paradigms.
- Value: ⭐⭐⭐⭐⭐ Provides a lightweight, high-efficacy, zero-retraining blueprint for hardening autonomous open-source agent deployments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Helpful to a Fault: Measuring Illicit Assistance in Multi-Turn, Multilingual LLM Agents](https://en.papernotes.org/ICML2026/llm_safety/helpful_to_a_fault_measuring_illicit_assistance_in_multi-turn_multilingual_llm_a/)
- [\[NeurIPS 2026\] ExploitGym: Can AI Agents Turn Security Vulnerabilities into Real Attacks?](exploitgym_can_ai_agents_turn_security_vulnerabilities_into_real_attacks.md)
- [\[NeurIPS 2026\] MindGuard: Guardrail Classifiers for Multi-Turn Mental Health Support](mindguard_guardrail_classifiers_for_multi_turn_mental_health_support.md)
- [\[NeurIPS 2026\] MJ: Multi-Turn LLM Jailbreaking via Decomposed Credit Assignment](https://en.papernotes.org/NeurIPS2026/llm_safety/mj_multi_turn_llm_jailbreaking_via_decomposed_credit_assignment/)
- [\[ICLR 2026\] A2ASecBench: A Protocol-Aware Security Benchmark for Agent-to-Agent Multi-Agent Systems](../../ICLR2026/llm_safety/a2asecbench_a_protocol-aware_security_benchmark_for_agent-to-agent_multi-agent_s.md)

</div>

<!-- RELATED:END -->

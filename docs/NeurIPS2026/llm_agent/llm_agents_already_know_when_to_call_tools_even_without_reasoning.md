---
title: >-
  [Paper Note] llm agents already know when to call tools - even without reasoning
description: >-
  [NeurIPS 2026][LLM Agent][tool-call decisions] Addressing excessive tool invocations by LLM agents, this paper builds When2Tool with 18 environments and controlled difficulty boundaries, revealing that pre-generation hidden states linearly encode tool necessity (AUROC 0.89-0.96) and proposing Probe&Prefill (<1ms overhead) to cut tool calls by 48% with minimal accuracy loss.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "tool-call decisions"
  - "linear probing"
  - "When2Tool"
  - "Probe&Prefill"
date: 2026-10-30
content_hash: 2565d95d6c4b0812
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/llm_agents_already_know_when_to_call_tools_even_without_reasoning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/llm_agents_already_know_when_to_call_tools_even_without_reasoning/) for clean math rendering, diagrams, and cross-venue search.

# llm agents already know when to call tools - even without reasoning

**Conference**: NeurIPS 2026  
**arXiv**: [2605.09252](https://arxiv.org/abs/2605.09252)  
**Code**: [https://github.com/Trustworthy-ML-Lab/when2tool](https://github.com/Trustworthy-ML-Lab/when2tool)  
**Area**: LLM Agent  
**Keywords**: tool-call decisions, hidden state probing, response prefill, When2Tool, inference efficiency  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/llm_agents_already_know_when_to_call_tools_even_without_reasoning/](https://en.papernotes.org/NeurIPS2026/llm_agent/llm_agents_already_know_when_to_call_tools_even_without_reasoning/)  

## TL;DR

This paper introduces When2Tool, the first controlled benchmark for tool-call decision-making, demonstrating that LLM pre-generation hidden states linearly encode tool necessity with high precision, and develops Probe&Prefill to prune nearly half of unnecessary tool calls with negligible accuracy loss.

## Background & Motivation

Tool-augmented large language models (LLM Agents) have demonstrated remarkable efficacy in software engineering, multi-step planning, and autonomous research. Nevertheless, existing tool-enabled agents exhibit a widespread propensity to call tools indiscriminately. Even when faced with elementary arithmetic or common factual queries where the model already has the requisite knowledge in its internal parameters, it frequently triggers costly external search or calculator APIs. In real-world enterprise deployments, these redundant calls accumulate substantial end-to-end latency and inflate API financial expenditures. Crucially, existing tool-use benchmarks universally assume every task strictly requires a tool, evaluating only syntactic call correctness while overlooking the model's meta-decision boundary between direct answering and external tool invocation.

Standard training-free interventions struggle with fundamental tradeoffs. Prompt engineering (Prompt-only) attempts to suppress tool use via cautionary system instructions, yet this results in indiscriminate global inhibition: hard tasks where tools are truly indispensable suffer severe accuracy penalties, incurring an exorbitant accuracy cost per saved call. Conversely, explicit verbal reasoning (Reason-then-Act) prompts the model to reflect on tool necessity in natural language before acting; however, this adds substantial token latency, remains poorly calibrated on nuanced decision boundaries, and can trigger outright execution collapse in certain model families (e.g., generating verbose rationales without producing executable tool calls).

The core question is whether models overcall because they fundamentally lack self-assessment capacity, or because autoregressive token generation fails to translate existing internal signals into proper behavioral decisions. Linear probing on pre-generation hidden states reveals that internal representations encode tool necessity with AUROC scores of 0.89–0.96 across diverse model architectures and scales. **Core idea: exploit the linear decodability of pre-generation last-token hidden states to compute tool necessity probability, and immediately inject a short steering prefix into the response buffer (Probe&Prefill), guiding the model to answer directly when capable and invoke tools only when needed at sub-millisecond overhead without retraining base model weights.**

## Method

### Overall Architecture

Probe&Prefill is an inference-time steering framework that requires neither gradient fine-tuning nor multi-step verbalized reasoning overhead. Its execution pipeline is piggybacked directly onto the standard prompt-encoding prefill forward pass used to compute the initial Key-Value cache. When a user prompt is processed, the system captures the hidden states at the final input token position across all Transformer layers. A lightweight, pre-trained linear probe calculates the probability that an external tool is required. Depending on whether this probability exceeds a tunable decision threshold $\tau$, the engine prefills the response buffer with a concise steering sentence (e.g., stating that the task can be solved directly or requires a tool). The base model then seamlessly continues autoregressive generation from this prefix.

The end-to-end decision pipeline consists of three tightly coupled stages: representation extraction, linear probe decoding with threshold gating, and steering prefill generation, as illustrated below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Prompt Input<br/>(Tool specifications + user query)"] --> B["Hidden State Extraction<br/>Shared prefill KV cache pass, capture last-token activations"]
    B --> C["Linear Probe Decoding<br/>Concatenate all-layer states into regularized logistic regression"]
    C -->|Threshold Gating| D{"Tool Necessity Check<br/>p < tau ?"}
    D -->|Yes: Tool Unnecessary| E["Steering Prefill: Direct Answer<br/>Prefill: 'I can solve this directly without using a tool.'"]
    D -->|No: Tool Necessary| F["Steering Prefill: Invoke Tool<br/>Prefill: 'I need to use a tool for this question.'"]
    E --> G["Autoregressive Direct Answer<br/>Generate solution directly into \\boxed{}"]
    F --> G2["Autoregressive Tool Invocation<br/>Generate formatted JSON tool call and wait for output"]
```

### Key Designs

**1. Hidden State Extraction: zero-overhead representation capture**

External judgment modules or secondary critique agents typically introduce double the forward-pass latency. Probe&Prefill recognizes that in autoregressive Transformer serving systems, computing the full prompt's Key-Value cache (the prefill phase) is an obligatory first step before decoding any response tokens. Probe&Prefill hooks into this mandatory forward pass, extracting the hidden representation vectors $h^{(l)} \in \mathbb{R}^{d}$ across all $L$ Transformer layers exclusively at the final input token position. These vectors are concatenated into a single global representation $\mathbf{x} = [h^{(1)}; h^{(2)}; \dots; h^{(L)}] \in \mathbb{R}^{L \cdot d}$. Because this operation involves only memory reading of already-computed tensor states, it incurs zero additional neural network forward passes.

**2. Linear Probe Decoding: full-layer implicit self-knowledge readout**

To supervise the linear probe, training tasks are evaluated under a forced no-tool regime: tasks where the model answers correctly without assistance are labeled as tool-unnecessary ($y=0$), while tasks that fail without tools are labeled as tool-necessary ($y=1$). An $L_2$-regularized logistic regression classifier is trained on these representations using minimal data (900 examples, or as few as 90 examples). The probe computes a linear logit $z = \mathbf{w}^\top \mathbf{x} + b$, which is mapped via temperature scaling $T$ into a calibrated necessity probability:

$$p = \sigma\left(\frac{\mathbf{w}^\top \mathbf{x} + b}{T}\right) = \frac{1}{1 + \exp\left(-\frac{\mathbf{w}^\top \mathbf{x} + b}{T}\right)}$$

Varying the decision threshold $\tau \in (0, 1)$ provides a continuous, monotonic operating curve for trading off accuracy against tool-call frequency: predictions with $p < \tau$ bypass tool calling, while $p \ge \tau$ enforce tool usage. Probing layer ablations confirm that concatenating representations across all layers systematically outperforms any isolated single layer, decoding latent self-assessment signals across the network with 0.89–0.96 AUROC.

**3. Response Prefilling: steering through soft and hard output constraints**

Once the probability $p$ is categorized against $\tau$, the model must act accordingly without derailment. Rather than perturbing internal attention weights or activations, Probe&Prefill injects a short prefix directly into the generation stream before decoding commences. In standard "Soft Prefill", natural language steering sentences are prepended: `I can solve this directly without using a tool.` when tools are unneeded, or `I need to use a tool for this question.` when tools are mandatory. This design preserves the model's ability to override erroneous probe predictions via self-attention context. For models exhibiting weak instruction adherence or catastrophic verbal collapse under prompt steering (such as Llama architectures), the method provides "Hard Prefill": directly prefilling `\boxed{` to force an immediate boxed answer, or `{"name":` to lock the output strictly into JSON tool calling, completely eliminating behavioral ambiguity.

### Loss & Training

The linear probe is trained independently of the base LLM on a CPU within seconds. Given $N$ collected training feature-label pairs $\{(\mathbf{x}_i, y_i)\}_{i=1}^N$, the objective is standard binary cross-entropy regularized by an $L_2$ penalty:

$$\mathcal{L}(\mathbf{w}, b) = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \log \sigma(\mathbf{w}^\top \mathbf{x}_i + b) + (1 - y_i) \log (1 - \sigma(\mathbf{w}^\top \mathbf{x}_i + b)) \right] + \frac{\lambda}{2} \|\mathbf{w}\|_2^2$$

The regularization parameter defaults to $\lambda = 10000$ (corresponding to $C = 10^{-4}$ in standard scikit-learn implementations), with temperature scaling parameter $T = 2.0$. Optimization is strictly convex and computationally trivial, requiring no GPU gradient memory.

## Key Experimental Results

### Main Results

Evaluations were conducted on the When2Tool benchmark comprising 18 distinct environments (15 single-hop and 3 multi-hop across computational scale, knowledge boundary, and execution tracking) with 2,250 single-hop test tasks across 6 models from Qwen and Llama families.

| Model | Method / Mode | Single-hop Acc (%) | Total Tool Calls (TC) | Hard Task Cost $\frac{\Delta\text{Acc}}{-\Delta\text{TC}}$ | Efficiency Assessment |
|---|---|---|---|---|---|
| Qwen3-1.7B | Default (Prompt-only) | 88.2 | 2709 | Baseline | Substantial overcalling on trivial tasks |
| Qwen3-1.7B | Sparse (Prompt-only) | 70.2 | 1611 | -37.7 | Drastic accuracy degradation on hard tasks |
| Qwen3-1.7B | Sparse + Reason-then-Act | 73.2 | 1161 | -30.0 | High token latency; limited accuracy recovery |
| Qwen3-1.7B | **Probe&Prefill ($\tau=0.5$)** | **88.3** | **2128** | **+5.3** | +0.1% Acc gain while reducing calls by 21.4% |
| Qwen3-4B-Inst. | Default (Prompt-only) | 89.2 | 2118 | Baseline | Standard operating regime |
| Qwen3-4B-Inst. | Sparse (Prompt-only) | 70.7 | 484 | -42.4 | Severe accuracy penalty per saved call |
| Qwen3-4B-Inst. | Sparse + Reason-then-Act | 72.5 | 535 | -36.6 | Reasoning fails to calibrate difficult tasks |
| Qwen3-4B-Inst. | **Probe&Prefill ($\tau=0.5$)** | **88.5** | **1309** | **+73.9** | 38.2% tool call reduction with only 0.7% Acc loss |
| Qwen3-14B | Default (Prompt-only) | 93.7 | 2211 | Baseline | High baseline capability with severe overcalling |
| Qwen3-14B | Sparse (Prompt-only) | 77.3 | 1020 | -58.4 | Extreme accuracy collapse on hard queries |
| Qwen3-14B | Sparse + Reason-then-Act | 85.5 | 1034 | -34.7 | Improved over prompt-only but still sub-optimal |
| Qwen3-14B | **Probe&Prefill ($\tau=0.5$)** | **92.4** | **1227** | **+1.4** | 44.5% call reduction while retaining 92.4% Acc |
| Llama-3.3-70B | Default (Prompt-only) | 83.1 | 4377 | Baseline | Severe tool overuse (>1.9 calls per task) |
| Llama-3.3-70B | Sparse + Reason-then-Act | 47.9 | 0 | -31.7 | Catastrophic collapse: zero valid tool calls |
| Llama-3.3-70B | **Probe&Prefill ($\tau=0.5$)** | **88.3** | **2871** | **+7.6** | +5.2% Acc improvement with 34.4% fewer calls |

### Ablation Study

Detailed ablations evaluate layer representations, prefill formats, dataset sizes, and full fine-tuning alternatives:

| Ablation Dimension | Configuration | Probe AUROC (Qwen-14B) | Test Acc (%) | Tool Calls (TC) | Operational Finding |
|---|---|---|---|---|---|
| Layer Selection | All Layers (Concatenated) | **0.957** | **92.4** | **1227** | Synergistic integration across depth is optimal |
| Layer Selection | Middle Layer Only (Layer 20) | 0.920 | 88.5 | 1340 | Strong capability signal emerges by middle layers |
| Layer Selection | Last Layer Only (Layer 40) | 0.929 | 89.1 | 1315 | Late layers outperform mid-layers but lag full stack |
| Steering Mode (Llama-70B)| Soft Prefill ($\tau=0.5$) | 0.936 | 88.3 | 2871 | High-capacity model partially resists natural text |
| Steering Mode (Llama-70B)| Hard Prefill ($\tau=0.5$) | 0.936 | 56.0 | 1830 | Syntactic enforcement dramatically curtails calls |
| Training Sample Volume | 10% Data (90 samples) | 0.882 | 89.2 | 1450 | Readily decodable with minimal data supervision |
| Training Sample Volume | 50% Data (450 samples) | 0.937 | 91.8 | 1280 | Performance gains saturate beyond 50% data |
| Fine-Tuning Comparison | Full SFT (4×GPUs, 2 epochs)| N/A (Generative) | 91.3 | 2140 | Increases raw Acc but fails to reduce tool calling |

### Key Findings

- **Tool necessity is linearly decodable from pre-generation representations**: Across all six evaluated models (1.7B to 70B parameters), a standard linear classifier extracts tool necessity from the final prompt token's hidden states with 0.89–0.96 AUROC, proving that LLMs internally discern their own operational limits.
- **Verbalized reasoning is brittle and superficial for tool decisions**: Prompting agents to reflect before acting (Reason-then-Act) introduces extra generation latency without improving the underlying decision boundary, causing catastrophic syntax degradation in Llama models where tool-call generation drops to zero.
- **Adaptive suppression avoids accuracy collapse on hard tasks**: Prompt-based suppression yields severe accuracy costs per saved call on hard tasks ($\frac{\Delta\text{Acc}}{-\Delta\text{TC}} = -30 \text{ to } -60$), whereas Probe&Prefill selectively eliminates easy unneeded calls while preserving critical hard-task calls, achieving an average hard-task cost of only -3.4.
- **Negligible inference overhead and robust out-of-distribution transfer**: The extraction and linear projection take less than 0.7 ms per query (<1% of prompt prefill latency). Furthermore, on the real-world Search-o1 agentic retrieval benchmark, the probe reduces search engine API queries by 20–56% without compromising task accuracy.

## Highlights & Insights

- **Disentangling internal representation from generation behavior**: The study uncovers a fundamental disconnect in LLM agents: models encode accurate self-knowledge regarding their computational and factual boundaries, yet autoregressive generation fails to faithfully surface this latent signal.
- **Elegant, zero-overhead training-free intervention (Probe&Prefill)**: By steering output sampling through a single prompt prefill sentence informed by internal logits, Probe&Prefill achieves smooth Pareto frontier control without GPU fine-tuning or runtime weight edits.
- **Principled When2Tool evaluation benchmark**: By constructing controlled difficulty boundaries across computational scale, knowledge boundaries, and execution reliability, When2Tool rectifies the evaluation bias of existing benchmarks that artificially mandate tool use on every sample.

## Limitations & Future Work

- **Author-admitted limitations**: Probing labels currently rely on binary ground-truth outcomes from unassisted execution; expanding to complex open-ended agent tasks without automated programmatic verification requires heuristic or reward-model proxies.
- **Practical deployment constraints**: Probe&Prefill requires access to Transformer hidden states during the initial prefill forward pass, restricting its application to self-hosted or open-weight inference runtimes (e.g., vLLM, SGLang, HuggingFace) while precluding black-box commercial APIs.
- **Future directions**: Integrating the linear probe's energy signal directly into decoding-time logit bias adjustments or using probe outputs as dense intrinsic rewards in reinforcement learning (e.g., PPO/GRPO) to natively calibrate tool-calling behaviors during post-training.

## Related Work & Insights

- **vs Toolformer / ToolLLM / Gorilla / BFCL**: Existing tool benchmarks prioritize parameter syntax and API schema formatting under the assumption that tools are universally required; When2Tool explicitly benchmarks the decision of *whether* to call a tool.
- **vs Verbal Reasoning (ReAct / Reflexion)**: ReAct incurs heavy token latency and reasoning drift; Probe&Prefill demonstrates that internal representation probing provides far more reliable decision calibration than explicit verbalization.
- **vs Representation Engineering & Activation Addition (ITI / RepEng)**: Whereas activation manipulation requires modifying hidden tensors across multiple transformer layers during inference, Probe&Prefill performs passive linear probing and steers behavior via standard prompt prefixing, preserving clean compatibility with optimized serving engines.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Pioneering empirical proof that tool necessity is linearly decodable in LLM hidden states, paired with an elegant, non-invasive prefill steering mechanism.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous coverage of 6 open models, 18 controlled environments (single- and multi-hop), latency benchmarks, extensive ablations, and real-world Search-o1 evaluation.
- Writing Quality: ⭐⭐⭐⭐⭐ Outstanding clarity, structured logical flow from failure diagnosis to representation probing and practical solution design.
- Value: ⭐⭐⭐⭐⭐ Immense practical utility for production agent systems, delivering 30%–50% tool API cost and latency reductions at near-zero engineering and computational overhead.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] To Call or Not to Call: Diagnosing Intrinsic Over-Calling Bias in LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/to_call_or_not_to_call_diagnosing_intrinsic_over_calling_bias_in_llm_agents/)
- [\[NeurIPS 2026\] AgentAbstain: Do LLM Agents Know When Not to Act?](agentabstain_do_llm_agents_know_when_not_to_act.md)
- [\[NeurIPS 2026\] Tools as Continuous Flow for Evolving Agentic Reasoning](https://en.papernotes.org/NeurIPS2026/llm_agent/tools_as_continuous_flow_for_evolving_agentic_reasoning/)
- [\[NeurIPS 2026\] How Do Agentic LLMs Decide to Call Tools? A Tool-Call Vector Shaped by Suppression](https://en.papernotes.org/NeurIPS2026/llm_agent/how_do_agentic_llms_decide_to_call_tools_a_tool_call_vector_shaped_by_su/)
- [\[NeurIPS 2026\] Agentic Abstention: Do Agents Know When to Stop Instead of Act?](agentic_abstention_do_agents_know_when_to_stop_instead_of_act.md)

</div>

<!-- RELATED:END -->

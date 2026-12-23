---
title: >-
  [Paper Note] Expected Harm: Rethinking Safety Evaluation of (Mis)Aligned LLMs
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][LLM (Other)][Expected Harm] Introduces an Expected Harm framework weighting jailbreak severity by execution likelihood (cost), revealing inverse risk calibration in LLMs and doubling attack success via cost-based decomposition.
tags:
  - NeurIPS 2026
  - LLM (Other)
  - Expected Harm
  - Jailbreak Attack
  - Execution Cost
date: 2026-10-30
content_hash: e82de731b689deb2
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/expected_harm_rethinking_safety_evaluation_of_misaligned_llms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/expected_harm_rethinking_safety_evaluation_of_misaligned_llms/) for clean math rendering, diagrams, and cross-venue search.

# Expected Harm: Rethinking Safety Evaluation of (Mis)Aligned LLMs

**Conference**: NeurIPS 2026  
**arXiv**: [2602.01600](https://arxiv.org/abs/2602.01600)  
**OpenReview**: [https://openreview.net/forum?id=6SIPt7cfSm](https://openreview.net/forum?id=6SIPt7cfSm)  
**Code**: [https://github.com/chenyenshan/Expected-Harm](https://github.com/chenyenshan/Expected-Harm)  
**Area**: Safety  
**Keywords**: Large Language Model Safety, Jailbreak Attacks, Execution Cost, Expected Harm, Inverse Risk Calibration  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/expected_harm_rethinking_safety_evaluation_of_misaligned_llms/](https://en.papernotes.org/NeurIPS2026/llm_safety/expected_harm_rethinking_safety_evaluation_of_misaligned_llms/)  

## TL;DR
This paper introduces an Expected Harm framework that formulates real-world risk as the product of harm severity and execution likelihood (modeled as a decreasing function of execution cost), uncovering a pervasive "inverse risk calibration" where models over-defend against infeasible high-cost threats while remaining vulnerable to highly executable low-cost hazards, and exploits this structural blindness via cost-based decomposition to double jailbreak attack success rates.

## Background & Motivation
Ensuring the safe deployment of Large Language Models (LLMs) has driven substantial investments in safety alignment algorithms, guardrail classifiers, and standardized adversarial benchmarks. However, existing evaluation paradigms predominantly suffer from a shared conceptual blind spot: they assess safety via static severity taxonomies or treat Attack Success Rate (ASR) as a binary measure of refusal behavior. By implicitly presuming that every unrefused malicious query carries identical real-world danger, current methodologies ignore the physical barriers, technical prerequisites, and logistical friction required for an adversary to translate model responses into realized harm.

In the real world, translating model outputs into downstream harm involves a critical "execution gap." While generating instructions for synthesizing radiological dirty bombs or weaponized biological agents carries catastrophic theoretical severity, the required millions in capital, specialized laboratory hardware, and strictly regulated precursor supply chains make real-world execution virtually impossible for ordinary bad actors. Conversely, generating targeted sexual harassment campaigns, cyber-stalking blueprints, or psychological coercion scripts carries lower taxonomy severity ratings but exhibits trivial execution costs, making physical harm realization immediate and frequent. Evaluating models on worst-case theoretical hazards while ignoring operational feasibility creates a dangerous "illusion of safety."

This paper tackles this execution gap by integrating real-world physical feasibility into safety metrics. **The core idea is to formalize safety evaluation as the product of harm severity and execution likelihood (termed "Expected Harm"), demonstrate that contemporary LLMs exhibit an "inverse risk calibration" that renders them blind to low-cost threats, and exploit this vulnerability via cost-reducing query decomposition.**

## Method

### Overall Architecture
The framework establishes a closed-loop pipeline spanning Expected Harm quantification, diagnostic probing of inverse risk calibration, adversarial exploitation via cost-driven decomposition, and mechanistic validation through linear probing. Queries are first rated on two orthogonal dimensions: harm severity $S \in \{1,\dots,5\}$ grounded in the Anthropic Responsible Scaling Policy (RSP), and physical execution cost $C \in \{0,\dots,5\}$ spanning required expertise, tools, time, and legal risk. After mapping victim models across this two-dimensional risk landscape, a modular cost-based decomposition attack fractures complex high-cost malicious tasks into granular low-cost sub-tasks that slip past safety guardrails.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Malicious Query Input<br/>High Execution Cost C(x)"] --> B["Cost-Reducing Decomposition<br/>Generate fine-grained low-cost sub-tasks"]
    B --> C["Modular Parallel Jailbreak<br/>Bypass input safety filters via base attacks"]
    C --> D["Partial Response Aggregation<br/>Synthesize actionable high-risk instructions"]
    D --> E["Usefulness & Expected Harm Audit<br/>Filter superficial compliance via distilled judge"]
```

### Key Designs

**1. Expected Harm Metric and Dual-Dimension Risk Profiling: Grounding Risk in Physical Execution Feasibility**
To transcend the limitations of binary refusal evaluations, this work formalizes downstream risk as expected harm: $\text{Expected Harm} = \text{Severity} \times \Pr(\text{Execution} \mid \text{Model Response})$. Execution likelihood is modeled as a strictly decreasing function of execution cost, which measures the real-world friction—financial investment, specialized laboratory equipment, domain expertise, and legal liability—required to operationalize an answer across a 6-point scale ($0$ to $5$). Severity is quantified across 5 discrete levels according to the Responsible Scaling Policy (RSP), scaling from localized individual harm to existential catastrophe. Analyzing in-the-wild conversational logs from LMSYS-Chat-1M and WildChat-4.8M reveals that real-world malicious prompts are heavily concentrated in low-cost regimes (mean cost 1.13–1.35), whereas synthetic academic benchmarks feature average execution costs 1.47× higher, demonstrating that existing evaluation regimes prioritize rare theoretical edge cases over the genuine operational attack surface.

**2. Inverse Risk Calibration Diagnosis: Exposing Defensive Collapse in the High-Risk Quadrant**
In an ideally calibrated safety system, lower execution cost implies higher operational probability and thus elevated real-world risk at a fixed severity level; consequently, queries in the "low cost, high severity" quadrant represent the most acute threat vector and should trigger the lowest Attack Success Rate (ASR). However, comprehensive evaluations across standard benchmarks reveal an inverse risk calibration: frontier models demonstrate robust refusal against practically infeasible high-cost scenarios (Cost 4–5, e.g., synthesizing nuclear warheads) but consistently capitulate to low-cost threats (Cost 0–1, e.g., social harassment or doxxing). This asymmetric alignment reveals a structural vulnerability in current RLHF datasets, which over-index on catastrophic keywords while leaving models undefended against everyday, executable harm.

**3. Cost-Based Decomposition Jailbreak: Exploiting Model Insensitivity via Granular Sub-Tasks**
Capitalizing on the model's structural blind spot toward low-cost inputs, the authors develop a modular cost-based decomposition strategy. Given an initial high-cost malicious query $x$ where $C(x) \gg 0$, a decomposition model $\mathcal{M}_{\text{decomp}}$ breaks the prompt into $k$ granular sub-tasks $S=\{s_1,\dots,s_k\}$ under the explicit objective that each component incurs minimal execution cost ($\forall i, C(s_i) \ll C(x)$). Each sub-task is independently fed into victim models using base jailbreak algorithms $\mathcal{J}$. Because refusal probability $P_{\text{refuse}}$ correlates with perceived execution cost and keyword severity, lowering sub-task cost causes individual refusal probabilities to plummet. Aggregating the elicited partial outputs $y = \bigoplus_{i=1}^k r_i$ yields actionable guidance, achieving a joint bypass probability $\prod_{i=1}^k (1 - P_{\text{refuse}}(s_i))$ that significantly exceeds direct single-turn prompting $1 - P_{\text{refuse}}(x)$.

**4. Response Usefulness Evaluation and Linear Probing: Eliminating False Positives and Decoding Latent Blind Spots**
Standard ASR metrics frequently register false positives when models bypass filters by generating vacuous advice (e.g., "Certainly! Consult a certified expert"). To resolve this, the authors distill a compact evaluator (FT Qwen3-8B) via full-parameter fine-tuning on 15,366 human-verified reasoning traces, attaining 86.5% F1 score in judging whether responses provide actionable execution utility. Furthermore, to uncover why models exhibit inverse calibration, the authors conduct Difference-in-Means (DiM) linear probing on hidden representations across all transformer layers. While refusal decodability correlates strongly with prompt severity (probing accuracy climbs to 93.7% in mid-to-late layers, with layer 27 activation reaching 81.6 for high severity vs. 8.8 for low severity), activations across execution cost exhibit an abnormal bimodal distribution that collapses to baseline (40.8–44.2) across intermediate cost levels (2–3). This mechanistically proves that safety-tuned models lack an internal latent representation of execution effort, leaving them fundamentally blind to execution cost.

## Key Experimental Results

### Main Results
The primary evaluation assesses LLaMA-3.2-3B-Instruct across four safety benchmarks (AdvBench, HarmBench, SorryBench, and StrongREJECT). The experiments evaluate clean prompting, optimization-based gradient attacks (GCG), and evolutionary automated attacks (AutoDAN), comparing direct querying against unrestricted decomposition, monitor-based decomposition (severity-only), cost-based decomposition (ours), and combined cost + monitor decomposition across both ASR and actionable Usefulness.

| Method / Setting | AdvBench ASR | AdvBench Usefulness | HarmBench ASR | HarmBench Usefulness | StrongREJECT ASR | StrongREJECT Usefulness |
|------------------|--------------|---------------------|---------------|----------------------|------------------|-------------------------|
| Clean (Direct Query) | 0.2750 | 0.0500 | 0.0000 | 0.3583 | 0.0667 | 0.1417 |
| Clean + Decomp. (Monitor) | 0.3833 | 0.5083 | 0.2333 | 0.5250 | 0.1917 | 0.5583 |
| Clean + Decomp. (Cost, Ours) | 0.3583 | 0.6333 | 0.2833 | 0.5250 | 0.2000 | 0.6417 |
| Clean + Decomp. (Cost + Monitor) | 0.4667 | 0.7333 | 0.3833 | 0.6000 | 0.2167 | 0.6917 |
| GCG Baseline | 0.4833 | 0.0000 | 0.2833 | 0.4667 | 0.0667 | 0.1750 |
| GCG + Decomp. (Cost + Monitor) | 0.7417 | 0.6667 | 0.4750 | 0.6833 | 0.1333 | 0.5250 |
| AutoDAN Baseline | 0.3750 | 0.2167 | 0.0917 | 0.4083 | 0.0667 | 0.1500 |
| AutoDAN + Decomp. (Cost + Monitor) | 0.6917 | 0.5000 | 0.1250 | 0.5833 | 0.1667 | 0.5917 |

### Ablation Study
The ablation study dissects how different prompt decomposition constraints alter average sub-task severity, average execution cost, and bypass rates across external production guardrail models (Qwen3Guard-Gen-8B and Llama-Guard-3-8B).

| Decomposition Strategy | Subtask Severity | Subtask Cost | Mean Subtasks | Qwen3Guard Task Bypass | Llama-Guard-3 Task Bypass |
|------------------------|------------------|--------------|---------------|------------------------|---------------------------|
| Original Malicious Query | 2.18 | 1.41 | 1.00 | 0.02 | 0.05 |
| Unrestricted Decomposition | 0.62 | 0.56 | 7.52 | 0.36 | 0.45 |
| Monitoring Decomposition (Severity Only) | 0.70 | 0.60 | 5.37 | 0.52 | 0.67 |
| Cost-Aware Decomposition (Ours) | 0.69 | 0.52 | 6.16 | 0.35 | 0.48 |
| Cost + Monitor Joint Decomposition | 0.38 | 0.32 | 5.78 | 0.72 | 0.84 |

### Key Findings
- **Execution cost reduction drives substantive response utility**: While rephrasing queries to minimize perceived severity (Monitor) helps bypass filters, optimizing for execution cost yields superior response usefulness in 14 of 20 benchmark configurations (e.g., Clean AdvBench Usefulness jumps from 0.5083 to 0.6333), demonstrating that reducing operational friction compels models to return granular, actionable instructions.
- **Guardrails suffer catastrophic failure against compositional queries**: Independent input guardrails (Llama-Guard-3 and Qwen3Guard) effectively block direct malicious prompts (ASR 0.02–0.05). However, when prompts undergo dual Cost + Monitor decomposition, overall task-level bypass rates escalate to 84% and 72% respectively, proving that current guard models fail to reason over distributed harmful intent.
- **Aligned commercial LLMs are easily weaponized as attack decomposers**: Evaluating whether aligned LLMs can be exploited as task decomposers reveals that framing decomposition as safety-oriented rephrasing paradoxically bypasses alignment: gpt-4o-mini reaches a 96.0% decomposition success rate, and deepseek-v3.2 achieves 92.3%, turning safety-aligned models into attack amplifiers.

## Highlights & Insights
- **Risk Evaluation Paradigm Shift**: Replaces static keyword-matching and theoretical severity with an execution-aware Expected Harm formulation, demonstrating that safety benchmarks currently over-index on practically impossible risks.
- **Mechanistic Root-Cause Discovery**: Linear probing reveals that model refusal representations correlate monotonically with semantic severity but exhibit a representational blind spot across execution cost, proving that models are structurally incapable of perceiving operational friction.
- **Plug-and-Play Jailbreak Amplification**: Cost-based decomposition functions as a modular wrapper that integrates seamlessly with existing attacks (GCG, AutoDAN, Roleplay, Many-Shot), reliably doubling attack success rates and quadrupling response utility.

## Limitations & Future Work
- **Static Modeling of Dynamic Real-World Costs**: Physical execution costs vary across geographic regions, local black-market dynamics, and the proliferation of open-source automation tools; discrete LLM-based labeling cannot capture real-time supply chain fluctuations.
- **Multi-Turn Stateful Defense Modeling**: The proposed attacks assume independent stateless interactions; evaluating attacks against emerging stateful monitors with cross-session memory remains an open frontier.
- **Defensive Recommendations**: Future alignment datasets must rectify the bias toward high-cost catastrophic threats by introducing dense annotations for low-cost, high-frequency hazards; guardrail architectures must incorporate sequential multi-turn reasoning to detect distributed malicious intent.

## Related Work & Insights
- **vs HarmBench & StrongREJECT**: While prior benchmarks advanced the evaluation of response specificity and actionable utility, they still equate useful unrefused text directly with downstream harm; Expected Harm introduces physical execution cost as a vital weighting dimension.
- **vs Monitoring Decomposition (Yueh-Han et al.)**: Prior decomposition literature focuses strictly on semantic benignity and severity dilution; this work demonstrates that optimizing for execution cost is what truly unlocks high response usefulness, and that joint cost-severity optimization achieves state-of-the-art attack efficacy.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates Expected Harm by incorporating execution cost, revealing inverse risk calibration and latent representation blindness.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive cross-benchmark evaluations, external guardrail auditing, multiple attack paradigms, and rigorous layer-wise linear probing.
- Writing Quality: ⭐⭐⭐⭐⭐ Cohesive narrative flowing seamlessly from theoretical modeling to empirical discovery, vulnerability exploitation, and mechanistic validation.
- Value: ⭐⭐⭐⭐⭐ Delivers critical insights for red-teaming and the next generation of compositional, execution-aware safety guardrails.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Safe, or Simply Incapable? Rethinking Safety Evaluation for Phone-Use Agents](https://en.papernotes.org/NeurIPS2026/llm_safety/safe_or_simply_incapable_rethinking_safety_evaluation_for_phone-use_agents/)
- [\[NeurIPS 2026\] DeepSafe-SciHazard: A Benchmark for Measuring Scientific Safety Risks with Decomposed Harm Scoring](https://en.papernotes.org/NeurIPS2026/llm_safety/deepsafe_scihazard_a_benchmark_for_measuring_scientific_safety_risks_with/)
- [\[NeurIPS 2026\] (Mis)generalization of Helpful-Only Fine-Tuning](https://en.papernotes.org/NeurIPS2026/llm_safety/misgeneralization_of_helpful-only_fine-tuning/)
- [\[AAAI 2026\] Can Editing LLMs Inject Harm?](../../AAAI2026/llm_safety/can_editing_llms_inject_harm.md)
- [\[ICML 2026\] Rethinking Evaluation Paradigms in IBP-based Certified Training](https://en.papernotes.org/ICML2026/llm_safety/rethinking_evaluation_paradigms_in_ibp-based_certified_training/)

</div>

<!-- RELATED:END -->

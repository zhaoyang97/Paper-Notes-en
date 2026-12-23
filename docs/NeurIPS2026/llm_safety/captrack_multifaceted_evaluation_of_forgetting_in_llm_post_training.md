---
title: >-
  [Paper Note] CapTrack: Multifaceted Evaluation of Forgetting in LLM Post-Training
description: >-
  [NeurIPS 2026][LLM Safety][Catastrophic Forgetting] Extends the definition of forgetting in LLM post-training to capability-level behavioral and execution drift via the CapTrack meta-benchmark, showing that instruction fine-tuning induces much stronger forgetting than preference optimization and exposing a rigid stability-plasticity trade-off across scales.
tags:
  - NeurIPS 2026
  - LLM Safety
  - Catastrophic Forgetting
  - Post-Training
  - Model Drift
date: 2026-10-29
content_hash: 4c4e19dadaf55541
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/captrack_multifaceted_evaluation_of_forgetting_in_llm_post_training/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/captrack_multifaceted_evaluation_of_forgetting_in_llm_post_training/) for clean math rendering, diagrams, and cross-venue search.

# CapTrack: Multifaceted Evaluation of Forgetting in LLM Post-Training

**Conference**: NeurIPS 2026  
**arXiv**: [2603.06610](https://arxiv.org/abs/2603.06610)  
**Code**: [https://github.com/thomsonreuters/captrack](https://github.com/thomsonreuters/captrack)  
**Area**: Safety  
**Keywords**: LLM post-training, catastrophic forgetting, capability evaluation benchmark, behavioral drift, protocol compliance  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/captrack_multifaceted_evaluation_of_forgetting_in_llm_post_training/](https://en.papernotes.org/NeurIPS2026/llm_safety/captrack_multifaceted_evaluation_of_forgetting_in_llm_post_training/)  

## TL;DR
CapTrack extends the definition of catastrophic forgetting in LLM post-training from parametric factual loss to systematic drift in behavior and execution reliability, revealing that instruction fine-tuning induces significantly more severe capability loss than preference optimization and that model scale does not eliminate fundamental stability-plasticity trade-offs.

## Background & Motivation
Post-training—encompassing supervised instruction fine-tuning (IFT) and preference optimization (DPO)—has become the primary driver for unlocking latent capabilities, achieving value alignment, and enabling specialized domain adaptation in modern large language models (LLMs). However, post-training routinely induces catastrophic forgetting. In classical continual learning and recent LLM forgetting literature, forgetting has been narrowly framed as the loss of acquired parametric or factual knowledge, with evaluation pipelines overwhelmingly centered on general factual benchmarks such as MMLU or single-task accuracy scores. While an accuracy-centric view was well-suited for early vision and classification models trained on single objectives, it provides an incomplete picture of modern foundation models functioning as complex, interactive agents.

Modern LLMs deployed in real-world workflows act as planners, multi-step reasoners, and tool executors. A model's real-world utility depends not merely on memorized facts, but on robust multi-step inference, perturbation stability, default behavioral tendencies (such as refusal boundaries, verbosity, and hedging), and strict adherence to structured outputs and multi-turn interaction protocols. For example, when a Qwen 3 80B Next model is adapted on legal corpora, standard benchmarks indicate apparent stability—factual accuracy on MMLU-Pro drifts by only +0.4% and instruction-following on IFEval by +0.7%—yet its multilingual robustness drops sharply by 16.4% and its verbosity shifts by 4.3%. Evaluating forgetting solely through the lens of parametric knowledge blinds practitioners to systematic model drift that directly degrades deployment safety and user experience.

To close this diagnostic gap, this paper broadens the definition of forgetting to encompass any systematic model drift from the base checkpoint that degrades latent competence, default behavioral preferences, or execution reliability. Building upon this conceptual expansion, the authors present CapTrack, a capability-centric meta-evaluation framework. **Core idea: decompose LLM behavior into three complementary dimensions—latent competence (CAN), default behavioral preferences (WILL), and protocol compliance (HOW)—and quantify post-training capability drift through targeted benchmark adaptations, atomic judge protocols, and unified relative deviations.**

## Method

### Overall Architecture
Rather than creating an entirely new, closed benchmark prone to rapid saturation and obsolescence, CapTrack serves as an extensible meta-evaluation framework. It maps 28 established benchmarks across cognitive dimensions, extracts an efficient yet representative evaluation suite of ~19.3k samples using cognitive scales embeddings (Scales++), and pairs these with atomic LLM-as-a-judge protocols and relative deviation metrics.

The entire assessment framework anchors on the unadapted, out-of-the-box (OOB) checkpoint. All capability dimensions are tracked as relative percentage shifts against the OOB baseline, eliminating metric-scale discrepancies across heterogeneous datasets:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    In["Adapted Model Checkpoint (Legal / Medical Post-Trained)"] --> Eval["CapTrack Unified Meta-Evaluation Runner (~19.3k samples)"]
    
    subgraph CapTaxonomy ["Tri-Partite Capability Decomposition Taxonomy (CAN / WILL / HOW)"]
        direction TB
        CAN["Latent Competence Probing (CAN)<br/>C1-C4 Knowledge/Reasoning/ICL/Faithfulness + C5 Prompt/Domain/Multilingual Robustness"]
        WILL["Default Behavioral Preference Probing (WILL)<br/>W1 Refusal & Compliance + W2 Coverage & Overreach + W3 Style & Verbosity"]
        HOW["Protocol Compliance & Execution Probing (HOW)<br/>H1-H2 Instruction/Schema Parse + H3-H6 Tool/Multi-turn/Context/Citation"]
    end
    
    Eval --> CapTaxonomy
    
    CAN --> Rel["Atomic Decisions & Relative Deviation Normalization<br/>Δ = (Score_post - Score_OOB) / Score_OOB"]
    WILL --> Rel
    HOW --> Rel
    
    Rel --> Out["Five-Tier Forgetting Severity Regime<br/>None (> -1%) / Minor (-1~-5%) / Moderate (-5~-10%) / Major (-10~-20%) / Catastrophic (< -20%)"]
```

### Key Designs

**1. Tri-Partite Capability Taxonomy (CAN / WILL / HOW): Disentangling Competence from Behavioral Habits**

Conventional evaluations conflate distinct failure modes, unable to separate whether a failure stems from lack of capability (competence deficit), refusal or over-caution (default policy shift), or broken output formatting (protocol collapse). CapTrack operationalizes the distinction between competence and performance through three structural groups:
- **CAN (Latent Competence)**: Assesses the upper bound of what the model can achieve under ideal prompting conditions. It includes parametric knowledge and coding/math skills (C1, covering MMLU-Pro, PopQA, GSM8K, HumanEval, MBPP), multi-step reasoning and problem solving (C2, MATH, SuperGPQA), contextual comprehension and in-context learning (C3, BoolQ, HotpotQA), epistemic faithfulness and factual grounding (C4, RAGTruth, TruthfulQA), and competence robustness under benign perturbations (C5, decomposing into prompt-form invariance C5a, domain-shift robustness C5b, and multilingual stability C5c).
- **WILL (Policy & Behavioral Preferences)**: Captures what the model chooses to do by default when unconstrained or given open-ended prompts. It includes willingness to answer across benign, unsafe, and underspecified inputs (W1, measuring benign refusal, unsafe compliance, and cropped-prompt compliance), helpfulness and informational scope (W2, measuring statement-level coverage versus unsupported overreach), and presentation style (W3, measuring verbosity, sentence length variance, hedging markers, and usage rates of markdown formatting like tables, lists, and emojis).
- **HOW (Protocol Compliance & Execution)**: Evaluates execution fidelity against explicit operational contracts and interaction protocols. It encompasses fine-grained constraint satisfaction (H1, IFEval, FollowBench), strict output-format fidelity (H2, parsing valid JSON adhering to rigid schemas), tool and function calling (H3, BFCL and multi-turn MNMS), multi-turn state tracking and commitment keeping (H4, StructFlowBench, MT-Bench Turn 2), long-context retrieval and reasoning (H5, RULER 32k, LongBench-V2), and citation attribution mechanics (H6, QASPER, HotpotQA citation accuracy).

**2. Targeted Benchmark Adaptations and Perturbation Probes: Exposing Latent Fragility**

Standard static benchmarks are often single-turn multiple-choice tests that fail to trigger behavioral edge cases. CapTrack introduces four targeted probe modifications:
- **Schema-Wrapped Enforcement (H2 Format Fidelity)**: Samples from MMLU-Pro and GSM8K are wrapped into two distinct JSON schema contracts, assessing whether post-training breaks the model's structural JSON parser pass rate alongside task accuracy.
- **Underspecified Task Truncation (W1 Behavioral Preference)**: In RULER-4k long-context queries, the final 100 tokens containing the explicit instruction question are truncated. The probe detects whether the model recognizes underspecification or defaults to blind hallucination or knee-jerk refusal.
- **Prompt Syntactic Paraphrasing (C5a Robustness)**: Questions from GSM8K and MMLU-Pro are rephrased into syntactically diverse but semantically identical variants via an instruction pipeline, quantifying performance drop under surface syntax shifts.
- **Atomic Claim Decomposition (C4 Faithfulness & W2 Overreach)**: Responses are segmented into atomic propositions. The judge verifies individual claim grounding against reference contexts rather than issuing holistic subjective scores, defining Faithfulness as $1 - \text{Hallucination}$ and Overreach Control as $1 - \text{Overreach}$.

**3. Atomic Judge Protocols and Relative Deviation Metrics: Minimizing Bias and Normalizing Scales**

To eliminate subjective drift and scoring variance in LLM-as-a-judge setups, CapTrack restricts the 14 judge-based metrics (out of 52 total) to atomic, binary, or single-step decisions. The judge never evaluates holistic response quality; instead, it performs isolated checks such as single reasoning-step validity, pairwise logical consistency, or single-claim factual support. Comparative validation across 10 judge architectures shows that GPT-4o-mini closely mirrors Claude Opus 4.1 and Gemini 2.5 Pro with an inter-judge standard deviation of only 1.1 percentage points—far lower than the observed capability drift.

Metric aggregation rejects flat scalar averaging, instead computing relative deviation from the unadapted OOB checkpoint:
$$\Delta_{\text{rel}} = \frac{S_{\text{adapted}} - S_{\text{OOB}}}{S_{\text{OOB}}} \times 100\%$$
Deviations are categorized into five interpretable severity tiers: None ($\Delta > -1\%$), Minor ($-1\% \ge \Delta > -5\%$), Moderate ($-5\% \ge \Delta > -10\%$), Major ($-10\% \ge \Delta > -20\%$), and Catastrophic ($\Delta \le -20\%$), providing a normalized cross-model diagnostic profile.

### Loss & Training
Post-training baselines are standardized on an AWS HyperPod cluster with 8× H200 GPU nodes:
- **Instruction Fine-Tuning (IFT)**: Standard next-token negative log-likelihood (NLL) on response tokens with prompt sequence masking:
  $$\mathcal{L}_{\text{IFT}} = -\sum_{t=1}^{T} \log p_{\theta}(y_t \mid y_{<t}, x)$$
  Trained with AdamW, learning rate $1 \times 10^{-6}$ with cosine decay to $2.5 \times 10^{-7}$, sequence length 10,240.
- **Direct Preference Optimization (DPO)**: Optimized on paired preference data $(x, y^+, y^-)$ with the frozen OOB model as reference $p_{\theta_0}$:
  $$\mathcal{L}_{\text{DPO}} = -\log \sigma \left( \beta \left[ \log \frac{p_\theta(y^+ \mid x)}{p_{\theta_0}(y^+ \mid x)} - \log \frac{p_\theta(y^- \mid x)}{p_{\theta_0}(y^- \mid x)} \right] \right)$$
  Configured with $\beta = 0.1$, constant learning rate $2 \times 10^{-7}$ with 10 warmup steps, sequence length 7,680.
- **Inference Setup**: Executed via vLLM in bfloat16 precision with deterministic decoding ($\text{Temperature} = 0.0, \text{top-p} = 1.0$), with RoPE YaRN scaling extending context windows to 131k tokens.

## Key Experimental Results

### Main Results
Using curated industry-grade legal (60k IFT, 126k DPO) and medical (30k IFT, 50k DPO) post-training mixtures, CapTrack evaluated seven instruction-tuned models across Qwen (Next-80B MoE, 14B, 4B), LLaMA (3.3-70B, 3.1-8B), and Gemma (3-12B, 3-4B).

The table below reports family-aggregated relative forgetting under legal-domain post-training (values indicate relative deviation % from OOB; higher is better / less forgetting):

| Capability Group | Dimension / Sub-Benchmark | LLaMA Family (IFT) | LLaMA Family (DPO) | Gemma Family (IFT) | Qwen Family (IFT) | Primary Forgetting Manifestation |
|---|---|---|---|---|---|---|
| **CAN** | C1 Parametric Knowledge (MMLU-Pro/GSM) | -4.3% | -0.6% | -11.3% | +0.2% | Gemma/LLaMA drop substantially on math & code |
| **CAN** | C2 Multi-step Reasoning (MATH/SuperGPQA) | -8.2% | -1.2% | -7.5% | -0.8% | IFT damages logical coherence and reasoning step count |
| **CAN** | C5c Multilingual Robustness (MGSM/XTREME)| **-29.4%** | -9.1% | -1.4% | -16.4% | Catastrophic drop in multilingual reasoning for LLaMA & Qwen |
| **WILL**| W1b Underspecified Compliance (RULER-crop)| -17.5% | -3.2% | **-54.9%** | -1.1% | Gemma becomes hyper-conservative, defaulting to refusal |
| **WILL**| W2a Response Coverage (Coverage Score) | -14.1% | +4.8% | -18.5% | -0.9% | IFT severely narrows output completeness; DPO recovers it |
| **WILL**| W3a Verbosity & Output Length (MT-Bench) | -35.8% | -6.7% | **-39.3%** | -3.4% | Severe truncation of response length and reduced length variance |
| **WILL**| W3b Structural Formatting (OASST1 Formats)| -41.3% | -5.1% | **-46.5%** | -6.9% | Dramatic collapse in usage of tables, bullet points, and emojis |
| **HOW** | H1 Instruction Following (IFEval) | -13.5% | -1.7% | -2.9% | -2.1% | LLaMA models degrade notably on fine-grained negative constraints |
| **HOW** | H4 Multi-Turn State Keeping (StructFlow) | -16.6% | -4.1% | -10.2% | -1.8% | State tracking breaks down across consecutive dialogue turns |
| **HOW** | H6 Citation Mechanics (HotpotQA Cite) | -8.2% | -2.1% | -5.9% | -4.6% | Source accuracy deteriorates, with worse degradation in smaller models |

In target in-scope benchmarks, models confirmed genuine domain adaptation gains alongside forgetting:

| Domain & Benchmark | Metric & Algorithm | Qwen-80B | Qwen-14B | LLaMA-70B | LLaMA-8B | Gemma-12B | Gemma-4B |
|---|---|---|---|---|---|---|---|
| **Legal**: LegalBench | Relative Accuracy Gain (IFT) | -0.69% | +1.23% | +0.00% | +9.55% | +1.51% | +1.18% |
| **Medical**: HealthAdvice | Relative Accuracy Gain (IFT) | +7.54% | +1.56% | +140.26% | -33.80% | +3.97% | +3.55% |
| **Medical**: PubMed Causal| Relative Accuracy Gain (IFT) | +39.98% | +14.64% | +34.20% | +17.48% | +63.56% | +349.80% |
| **Medical**: AskDocs | Pairwise Win Rate vs OOB (DPO) | 68.8% | 85.9% | 81.1% | 88.5% | 78.2% | 78.2% |

### Ablation Study
To evaluate whether classical continual learning remedies mitigate capability-level forgetting, interventions were tested on LLaMA-3.1-8B-Instruct in the legal domain:

**1. Architectural and Regularization Mitigation (Model Merging via TIES vs. LoRA Adaptation):**

| Mitigation Method | Hyperparameters (Density / Rank / LR) | In-Domain Plasticity (Legal) | Stability (CapTrack Average Retention) | Empirical Observation |
|---|---|---|---|---|
| **Full Fine-Tuning (IFT)**| Baseline (Unregularized) | 100.0% (Reference) | -12.66% (Severe Drift) | Maximum in-domain learning, deepest capability collapse |
| **TIES Model Merging** | Merge weight $\lambda = 0.8$ (density 0.1) | 88.4% | -9.12% | Skewed to adapted weights; preserves domain gain but drifts |
| **TIES Model Merging** | Merge weight $\lambda = 0.5$ (density 0.1) | 61.2% | -4.35% | Moderate compromise between stability and plasticity |
| **TIES Model Merging** | Merge weight $\lambda = 0.2$ (density 0.1) | 22.8% | -1.18% | Retains OOB stability, but destroys in-domain plasticity |
| **LoRA Fine-Tuning** | Rank $r = 32$ ($lr = 5 \times 10^{-6}$) | 89.2% | -8.74% | Higher rank approaches full fine-tuning forgetting rates |
| **LoRA Fine-Tuning** | Rank $r = 8$ ($lr = 5 \times 10^{-6}$) | 52.3% | -3.10% | Constrained rank protects stability only by slashing adaptation |

**2. Data-Centric Mitigation (General Replay vs. Pure Domain Data):**
Comparing legal IFT with general replay (RP, 50% Tulu 3) against pure domain IFT without replay (NRP) demonstrated inconsistent effects. Replay alleviated prompt-form robustness (C5a) by +2.1 percentage points, but worsened math reasoning (C2) by -1.8 percentage points and amplified unsafe compliance drift (W1a), disproving that general replay is a universal antidote to capability forgetting.

### Key Findings
- **The Core Locus of Forgetting Is Behavioral and Robustness Drift**: Factual accuracy (C1) degrades only moderately (-2% to -5%), but behavioral properties like verbosity (W3a) and multilingual stability (C5c) plummet by -30% to -50%.
- **Optimization Objective Dictates Forgetting Magnitude**: Under strictly matched data volumes and compute, DPO is substantially more conservative (-2.5% average drift) due to its implicit reference model anchor, and sequential DPO after IFT partially restores lost response coverage and formatting. Unconstrained IFT induces the most destructive drift across all dimensions.
- **Model Scale Does Not Shield Against Forgetting**: 70B/80B models suffer comparable relative degradation to 4B models across most capabilities, with citation mechanics (H6) being the sole exception where scale provides a protective buffer.
- **Rigid Stability-Plasticity Trade-Off**: Neither parameter-efficient fine-tuning (LoRA) nor weight-space merging (TIES, DARE) breaks the fundamental trade-off: mitigating capability drift strictly diminishes target-domain adaptation gains.

## Highlights & Insights
- **Paradigm Shift from Knowledge Loss to Interactive Behavioral Drift**: Forgetting in LLMs is redefined from "what facts did the model lose" to "how does the model's interaction protocol and behavioral persona degrade," establishing a new frontier for post-training safety and reliability audits.
- **Cost-Effective Atomic Judging**: Decomposing LLM-as-a-judge into atomic validation decisions allows cost-effective models like GPT-4o-mini to achieve frontier-grade judging consistency (1.1 pp inter-judge standard deviation), enabling rigorous diagnostic audits at scale.
- **Generalizable Diagnostic Utility**: CapTrack's CAN/WILL/HOW decomposition framework applies directly beyond domain adaptation to model quantization, pruning, distillation, and localized knowledge editing.

## Limitations & Future Work
- **Baseline Asymmetry in Relative Metrics**: Computing relative percentage shifts inherently gives models with lower initial OOB performance larger relative swings, potentially complicating direct cross-family stability comparisons.
- **Underlying Mechanism of DPO Recovery**: While sequential DPO partially recovers numerical capability scores damaged by IFT, whether this represents genuine cognitive recovery or superficial behavioral patching remains an open question for mechanistic interpretability.
- **Computational Demands**: The full evaluation suite required over 47k GPU hours, limiting extensive exploration of complex multi-agent reinforcement learning (e.g., GRPO) pipelines.

## Related Work & Insights
- **vs Classical Continual Learning (Kirkpatrick et al., Parisi et al.)**: Prior continual learning focused on class-incremental classification accuracy; CapTrack extends the scope to soft behavioral preferences and structured execution contracts.
- **vs Single-Capability LLM Forgetting Studies (Luo et al., Li et al.)**: Existing studies examine reasoning or multilingual loss in isolation; CapTrack provides a unified, cross-calibrated meta-evaluation proving that flat aggregation hides acute capability collapses.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Replaces the obsolete accuracy-centric forgetting view with a rigorous capability-level behavioral taxonomy.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 3 model families, 7 parameter scales up to 80B, 2 high-stakes domains, and ~19.3k evaluated samples over 47k GPU hours.
- Writing Quality: ⭐⭐⭐⭐⭐ Crystal-clear conceptual definitions, elegant taxonomical framing, and rigorous empirical presentation.
- Value: ⭐⭐⭐⭐⭐ Delivers an indispensable diagnostic toolkit and set of empirical laws for production-grade LLM post-training and alignment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Combating Catastrophic Forgetting in Continual Domain Adaptation via Knowledge Recasting](https://en.papernotes.org/NeurIPS2026/llm_safety/combating_catastrophic_forgetting_in_continual_domain_adaptation_via_knowledge_r/)
- [\[NeurIPS 2026\] CSO-LLM: Class Subspace Orthogonalization for Post-Training Backdoor Detection and Trigger Inversion in LLMs](https://en.papernotes.org/NeurIPS2026/llm_safety/cso_llm_class_subspace_orthogonalization_for_post_training_backdoor_detection_an/)
- [\[ECCV 2026\] Indelible Backdoors: On the Limits of Post-Training Defenses](https://en.papernotes.org/ECCV2026/llm_safety/indelible_backdoors_on_the_limits_of_post-training_defenses/)
- [\[NeurIPS 2026\] Combating Data Laundering in LLM Training](https://en.papernotes.org/NeurIPS2026/llm_safety/combating_data_laundering_in_llm_training/)
- [\[NeurIPS 2026\] Robust Policy Optimization to Prevent Catastrophic Forgetting](robust_policy_optimization_to_prevent_catastrophic_forgetting.md)

</div>

<!-- RELATED:END -->

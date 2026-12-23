---
title: >-
  [Paper Note] The Selection Effect: Why Compact LLM Verifiers for Emotion Classification Fail Behind Encoder Confidence Gates
description: >-
  [EMNLP 2026][LLM Agent][Selective Routing] Evaluates compact LLM verifiers behind confidence-gated encoders for emotion classification, discovering that uncertainty selection enriches human annotation ambiguity and novelty where LLMs fail to beat pure encoder abstention.
tags:
  - EMNLP 2026
  - LLM Agent
  - Selective Routing
  - Verifier
  - Conformal Prediction
date: 2026-11-10
content_hash: 4b2060659674a0af
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/the_selection_effect_why_compact_llm_verifiers_for_emotion_classification_fail_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/the_selection_effect_why_compact_llm_verifiers_for_emotion_classification_fail_/) for clean math rendering, diagrams, and cross-venue search.

# The Selection Effect: Why Compact LLM Verifiers for Emotion Classification Fail Behind Encoder Confidence Gates

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1049/)  
**Code**: [https://github.com/tikhomirovd/selective-emotion-classification](https://github.com/tikhomirovd/selective-emotion-classification)  
**Area**: LLM Agent  
**Keywords**: Compact LLM Verifiers, Selection Effect, Selective Routing, Confidence Gating, Split-Conformal Prediction  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/the_selection_effect_why_compact_llm_verifiers_for_emotion_classification_fail_/](https://en.papernotes.org/EMNLP2026/llm_agent/the_selection_effect_why_compact_llm_verifiers_for_emotion_classification_fail_/)  

## TL;DR
By formalizing inference-time verification as cost-aware selective routing across closed-label emotion benchmarks, this paper discovers a fundamental selection effect: confidence gates forward an ambiguous and novel slice where compact LLM verifiers fail to beat the supervised encoder itself, rendering pure encoder abstention and split-conformal gating strictly superior on the Pareto frontier.

## Background & Motivation
Multi-agent systems leveraging large language models increasingly employ compact verifiers (typically in the 3B-4B parameter regime) to inspect and correct predictions made by lightweight primary models, seeking an optimal balance between quality and inference overhead. In closed-label classification scenarios such as Ekman-7 emotion categorization, supervised discriminative encoders (e.g., RoBERTa or DeBERTa) present massive inductive advantages from task-specific fine-tuning on fixed label sets, alongside millisecond-level inference latencies. Compact LLMs, in contrast, provide broad semantic understanding and flexible zero-shot reasoning, but incur deployment latencies 70× to over 1000× higher. The prevailing intuition in cascading workflows posits that an encoder can process the overwhelming majority of straightforward queries cheaply, routing only its uncertain tail to a compact verifier to achieve high accuracy without paying LLM costs across the entire corpus.

However, this design presupposes that encoder uncertainty aligns cleanly with LLM correctability. Most agent evaluations benchmark model capabilities over full, unbiased test splits where language models appear broadly competent. Yet once an uncertainty gate is placed ahead of the verifier, the inputs reaching the second stage are no longer independent and identically distributed queries. Instead, they constitute an intensely filtered conditional slice. Why is an encoder uncertain about a specific utterance? If its low confidence is triggered by intrinsic ambiguity, conflicting human annotations, or out-of-distribution label shifts, then an LLM sharing the exact same categorical label taxonomy cannot magically manufacture unambiguous truth. Under such conditions, the standalone superiority of a large model may evaporate entirely when conditioned on the encoder's reject region.

To resolve whether compact verifiers are genuinely Pareto-justified when an in-domain supervised encoder already exists, this paper conducts an exhaustive multi-objective search over gating mechanisms, decision thresholds, and seven verifier architectures across multiple random seeds, encoder backbones, and languages. **Core idea: by casting inference-time verification as a cost-aware selective routing problem, this work reveals a pervasive "selection effect" where confidence gates selectively funnel samples characterized by irreducible human annotation disagreement and representation novelty into the verification queue, causing compact LLM verifiers to match or underperform the encoder on the conditional slice and fall entirely off the high-quality, low-cost Pareto frontier.**

## Method

### Overall Architecture
The framework formalizes inference-time verification as a three-objective selective routing optimization problem. Given an input text, a fine-tuned discriminative encoder produces raw logits over a closed label set, which are calibrated via temperature scaling fitted on a validation split. A confidence function calculates a gating score $\gamma = \phi(p)$. Inputs with confidence exceeding a configuration threshold $\theta_c$ enter the accepted set and are assigned the encoder's prediction. The remaining uncertain inputs enter the forwarded set (the conditional slice), where the system decides whether to abstain entirely or escalate the query to one of seven candidate verifier slots.

To rigorously trace the complete cost-quality trade-off rather than evaluating arbitrary heuristic cutoffs, the authors perform multi-objective optimization via NSGA-II over the tuple $c = (\phi, \theta_c, g, T)$, maximizing accepted-set Macro-F1 and sample coverage under an empirical 5% error constraint while minimizing normalized inference cost. To benchmark against a mathematically sound, distribution-free baseline that avoids overfitting heuristic thresholds, the pipeline additionally integrates a split-conformal prediction mechanism that accepts predictions only when the calibrated prediction set is a singleton.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Text x"] --> B["Calibrated Confidence Gating<br/>Temperature-scaled posterior & margin score"]
    B -->|Confidence > Threshold| C["Direct Encoder Acceptance<br/>High-confidence predicted label"]
    B -->|Confidence <= Threshold| D["Conditional Forwarded Slice<br/>Enriched for ambiguity & novelty"]
    D --> E["Verifier Slot Resolution<br/>7 candidate slots or pure abstention"]
    E --> F["Multi-Objective Pareto Search<br/>NSGA-II joint optimization of F1, coverage, cost"]
    D -.->|Alternative path| G["Split-Conformal Abstention<br/>Accept singleton sets, reject multi-sets"]
```

### Key Designs

**1. Cost-Aware Selective Routing and Multi-Objective Frontier Search: Uncovering the True Quality-Latency Trade-Off**

Conventional cascade workflows frequently claim accuracy gains by evaluating verifiers on unconstrained ad-hoc subsets while disregarding the massive computational latency introduced by LLM generation. To establish a rigorous decision-theoretic foundation, each candidate router configuration $c = (\phi, \theta_c, g, T)$ parameterizes a confidence function $\phi$ (probability margin, maximum probability, or entropy-derived confidence), an acceptance threshold $\theta_c \in [0.30, 0.99]$, a verifier slot $g$ (including the zero-cost null option $g = \emptyset$), and a temperature setting $T$. The search maximizes the vector objective:
$$F(c) = (F_{1,\text{acc}}(c), \text{Cov}_{5\%}(c), -\text{cost}(c))$$
where $F_{1,\text{acc}}$ is the macro-F1 over the accepted partition $A_c = \{x : \gamma(x) > \theta_c\}$, and $\text{Cov}_{5\%}$ denotes the fraction of test samples accepted while strictly maintaining an empirical error rate below 5% (penalized to zero upon violation). The cost term utilizes a normalized pricing model (encoder forward = 1.0, confidence evaluation = 0.1, compact LLM call = 10.0). Because actual measured hardware latency benchmarks compact LLM calls at 70× to 102× and multi-agent committees at 735× to 1232× relative to an encoder forward, this 10× pricing proxy deliberately favors LLM verifiers. Optimizing this front using NSGA-II over 15 generations with a population of 20 isolates true Pareto-optimal topologies.

**2. Seven-Slot Verifier Design Space with Non-LLM Controls: Systematically Isolating Topology and Supervision Variables**

To ensure the empirical conclusions are not an artifact of a specific prompt template or naive decoding strategy, the evaluation explores seven distinct verifier configurations: (1) Zero-shot Qwen3.5-4B, probing baseline linguistic common-sense without task tuning; (2) LoRA-tuned Qwen3.5-4B (rank 16, target modules {q_proj, v_proj}, trained on task splits), testing whether in-domain supervised fine-tuning bridges the conditional verification gap; (3) $k=3$ majority voting, examining whether multi-sample aggregation mitigates stochastic failure modes; (4) $k=5$ self-consistency, probing whether sampling variance constrains the verifier; (5) Heterogeneous role voting (Lexical, Contextual, and Logic roles inspired by BertMAS), evaluating role-specialized diversity; (6) MultiAgentESC-style pipeline routing, evaluating explicit collaborative multi-agent communication; and (7) A second independent encoder, serving as a non-LLM control to determine whether an alternative discriminative perspective suffices. Crucially, the search includes pure abstention ($g = \emptyset$) at zero cost, testing directly whether querying a verifier provides any statistical lift over declining to predict.

**3. Selection Effect Characterization across Six Alternative Escalation Gates: Diagnosing the Ambiguity Bottleneck**

To establish whether the failure of verifiers is caused by the confidence threshold itself, the authors subject the forwarded slice to six alternative escalation triggers matched at identical forwarding budgets: ensemble disagreement across random encoder seeds, cross-architecture disagreement between RoBERTa and DeBERTa-v3, a logistic regression learned router trained on calibrated features (validation AUC $\approx 0.76$), representation-space $k$NN distance to training embeddings, Mahalanobis distance under Ledoit-Wolf covariance estimation, and an idealized Error Oracle that forwards precisely the encoder's incorrect predictions. By joining test instances with granular multi-annotator vote distributions, the authors decompose verifier predictions into true corrections versus corruptions, proving that the conditional slice selectively concentrates instances where human annotators themselves fail to reach agreement.

**4. Split-Conformal Prediction Safety Wrapper: Providing Distribution-Free Finite-Sample Error Guarantees**

Heuristic validation-tuned confidence thresholds often suffer from distribution drift, allowing the test-side accepted error to leak above the nominal 5% target (empirically reaching $\approx 8.7\%$). To establish a principled, non-parametric baseline that eliminates LLM calls entirely, the pipeline implements split-conformal prediction. Given a calibration split of $n$ instances, nonconformity scores are computed as $s_i = 1 - p_{y_i}$. The critical threshold $\hat{q}$ is set to the $\lceil(n+1)(1-\alpha)\rceil$-th smallest value, forming the test prediction set:
$$S(x) = \{y \in \mathcal{Y} : p_y \ge 1 - \hat{q}\}$$
The router accepts the encoder's top prediction if and only if $S(x)$ is a singleton set ($|S(x)| = 1$). If the prediction set contains multiple plausible classes or becomes empty, the query is abstained from immediately. This guarantees finite-sample coverage control without incurring the extreme latency overhead of secondary LLM verification.

## Key Experimental Results

### Main Results
The primary benchmark assesses selective routing on GoEmotions (GE, in-domain fine-tuning) and EmpatheticDialogues (ED, zero-shot transfer) mapped to Ekman-7 emotional categories. Fine-tuned RoBERTa-base serves as the core encoder, alongside DeBERTa-v3-base and a $k=3$ unanimous encoder ensemble.

| System / Configuration | Enc. Calls | LLM Calls | Rel. Latency | GE Full F1 | GE Sel. F1 | GE Coverage | ED Full F1 | ED Sel. F1 | ED Coverage |
|---|---|---|---|---|---|---|---|---|---|
| **Block 1: Full-Coverage Systems** | | | | | | | | | |
| RoBERTa FT (Base) | 1 | 0 | 1× | 0.623±0.005 | – | – | 0.493±0.004 | – | – |
| Qwen3.5-4B (Single) | 0 | 1 | 102× | 0.429 | – | – | 0.558 (7-shot) | – | – |
| Multi-call LLM Committees | 0 | 3-5 | 735-1232× | 0.341-0.442 | – | – | – | – | – |
| LoRA Qwen3.5-4B | 0 | 1 | 70× | 0.608 | – | – | 0.534 | – | – |
| **Block 2: Selective Routers** | | | | | | | | | |
| Encoder-first selective router | 1 | 0 | 1× | – | **0.828±0.003** | 0.226±0.004 | – | – | 0.000±0.000 |
| DeBERTa-v3-base router | 1 | 0 | 1.5× | 0.614±0.005 | 0.760±0.012 | 0.239±0.007 | – | – | – |
| $k=3$ RoBERTa unanimous subset | 3 | 0 | 3× | – | 0.659 | **0.875** | – | – | – |
| Sole LLM-slot Pareto endpoint | 1 | 2.09 | ≈516× | 0.470 | 0.824 | 0.221 | – | – | – |
| **Block 3: Split-Conformal Abstention** | | | | | | | | | |
| Conformal ($\alpha = 0.05$) | 1 | 0 | 1× | – | 0.807±0.022 | 0.242±0.042 | – | 0.132±0.006 | 0.010±0.003 |
| Conformal ($\alpha = 0.10$) | 1 | 0 | 1× | – | 0.817±0.005 | 0.366±0.023 | – | 0.256±0.017 | 0.071±0.009 |
| Conformal ($\alpha = 0.20$) | 1 | 0 | 1× | – | 0.705±0.012 | 0.655±0.019 | – | 0.525±0.010 | 0.251±0.001 |

### Ablation Study
On the GoEmotions conditional forwarded slice generated by the confidence gate (forwarding rate 67.9%, mean slice size 3685 examples, encoder slice accuracy 0.586±0.014 across 3 seeds), the performance deficit $\Delta$ (verifier minus encoder accuracy) is systematically evaluated across verifier architectures, parameter scale ladders, and alternative routing triggers:

| Verifier / Scale Ladder / Routing Gate | Slice Accuracy | $\Delta$ vs. Encoder | Stouffer $p$-value | Hybrid F1 (20% Budget) | Hybrid F1 (67.9% Budget) |
|---|---|---|---|---|---|
| **Verifiers Behind Confidence Gate** | | | | | |
| Qwen3.5-4B LoRA | 0.584±0.012 | -0.002±0.002 | 0.68 (tie) | 0.620 | 0.610 |
| Qwen3.5-4B Zero-shot | 0.406±0.004 | -0.181±0.010 | $<10^{-3}$ | 0.600 | 0.479 |
| Qwen3.5-9B Dense | 0.374±0.008 | -0.212±0.006 | $<10^{-3}$ | 0.584 | 0.442 |
| Qwen3.5-27B Dense | 0.394±0.006 | -0.192±0.009 | $<10^{-3}$ | 0.582 | 0.452 |
| Qwen3.5-122B-A10B MoE | 0.382±0.008 | -0.204±0.006 | $<10^{-3}$ | 0.578 | 0.445 |
| Qwen3.5-397B-A17B MoE | 0.374±0.008 | -0.212±0.006 | $<10^{-3}$ | 0.571 | 0.444 |
| Qwen3.7-Max (Frontier API) | 0.365±0.006 | -0.221±0.008 | $<10^{-3}$ | 0.566 | 0.439 |
| Homogeneous Voting $k=3$ | 0.418±0.003 | -0.168±0.011 | $<10^{-3}$ | 0.596 | 0.440 |
| Self-Consistency $k=5$ | 0.413±0.004 | -0.174±0.011 | $<10^{-3}$ | 0.597 | 0.438 |
| Heterogeneous Voting $k=3$ | 0.422±0.005 | -0.164±0.009 | $<10^{-3}$ | 0.599 | 0.460 |
| MultiAgentESC Architecture | 0.314±0.005 | -0.272±0.009 | $<10^{-3}$ | 0.561 | 0.363 |
| Gemma3-4B Zero-shot | 0.326±0.004 | -0.261±0.010 | $<10^{-3}$ | – | – |
| **LoRA-Qwen Across Gating Rules (67.9% Budget)** | | | | | |
| Confidence Gate (Margin, J=1.00) | 0.584 | -0.002 | 0.68 | 0.620 | 0.610 |
| Ensemble Disagreement (J=1.00) | 0.584 | -0.002 | 0.64 | 0.621 | 0.610 |
| Cross-Arch Disagreement (J=1.00) | 0.584 | -0.002 | 0.62 | 0.624 | 0.610 |
| Learned Router LR (J=0.93) | 0.582 | -0.004 | 0.49 | 0.616 | 0.610 |
| $k\text{NN}$ Embedding Novelty (J=0.76) | 0.581 | -0.005 | 0.35 | 0.616 | 0.610 |
| Mahalanobis Novelty (J=0.73) | 0.584 | -0.002 | 0.69 | 0.619 | 0.611 |
| Error Oracle (J=0.93) | 0.589 | +0.003 | 0.38 | 0.694 | 0.614 |

### Key Findings
- **The Selection Effect is an Impassable Statistical Barrier**: On GoEmotions in-domain, task-supervised LoRA-Qwen merely ties the encoder on the rejected slice ($\Delta = -0.002$, $p=0.68$), while all zero-shot, few-shot, self-consistency, and multi-agent systems crash by 16% to 27% below encoder accuracy ($p < 10^{-3}$). Fine-grained error decomposition reveals that LoRA-Qwen's apparent corrections are almost purely driven by an extreme neutral class bias (+315 net correct), which is entirely negated by corrupting true instances of joy, anger, and surprise (-308 net error).
- **Model Parameter Scaling Does Not Alleviate the Deficit**: Scaling the Qwen3.5 family across two orders of magnitude (4B, 9B, 27B, 122B-A10B, 397B-A17B, and Qwen3.7-Max) leaves the slice deficit completely flat ($\Delta \in [-0.221, -0.181]$), while overall hybrid macro-F1 monotonically declines with model scale (from 0.600 down to 0.566 at a 20% budget, trailing the 0.618 encoder baseline). This demonstrates that the bottleneck is conditional task alignment rather than parameter capacity.
- **In-Domain Supervision Decides Escalation Feasibility**: Across four distinct benchmarks, whenever an in-domain encoder is available (GoEmotions, AG News with encoder 0.936 vs LLM 0.812, and Russian CEDR with 0.841 vs 0.828), escalation deteriorates end-to-end performance. Conversely, on EmpatheticDialogues—where the encoder is transferred zero-shot and achieves only 0.493—escalation yields dramatic improvements ($\Delta = +0.142$ to $+0.252$, boosting hybrid F1 to 0.636). This confirms that escalation pays only when the primary encoder has never observed in-domain training labels.
- **The Forwarded Slice Traces Irreducible Human Label Ambiguity**: Granular alignment with multi-rater data shows the forwarded slice exhibits a mean annotator agreement plurality of only 0.713 (compared to 0.882 for accepted examples), with full agreement collapsing from 64.4% to 24.8%. Over 70% of forwarded examples possess annotator agreement $\le 0.75$, and encoder/verifier accuracies rise and fall in tandem with human consensus.

## Highlights & Insights
- **Multi-Objective Search Exposes Multi-Agent Overhead**: By incorporating measured latency into NSGA-II Pareto search under an artificially favorable 10× LLM pricing proxy (where actual wall-clock latency is 70×-1232×), the search eliminates all LLM verifier configurations from the practical frontier, illustrating the inefficiency of cascading architectures in narrow classification domains.
- **Unveiling the Selection Effect in Cascade Pipelines**: While conventional benchmarks evaluate models on unbiased full distributions, hierarchical routing inevitably induces severe conditional distribution shift. Removing confident instances enriches ambiguous boundary samples where models sharing the same label taxonomy fail simultaneously.
- **Split-Conformal Abstention as an Optimal Zero-Cost Safety Guard**: Instead of escalating uncertain samples to an expensive, equally uncertain LLM verifier, deploying split-conformal singleton acceptance offers mathematically bounded error control at 1× encoder latency, achieving an accepted-set F1 of 0.817 without calling any external model.

## Limitations & Future Work
- **Limitations Acknowledged by Authors**: First, task-specific fine-tuning was evaluated only at the 4B parameter scale due to compute constraints; supervised tuning on larger open models remains unexplored. Second, only GoEmotions provides granular per-annotator voting records, preventing direct quantification of human label ambiguity on the other benchmarks. Third, inference latency varies across local quantized Ollama instances and remote closed APIs. Fourth, the empirical scope is restricted to closed categorical emotion classifications, leaving continuous affective dimensions and multimodal interactions for future work.
- **Identified Research Blind Spots**: Gating mechanisms relied primarily on confidence margins and density novelty without investigating learned feature-level abstention frameworks (such as SelectiveNet) or test-time sample adaptation.
- **Future Directions**: Extending the protocol to continuous emotion prediction (Valence-Arousal-Dominance) via conformalized quantile regression, and investigating whether open-ended, taxonomy-free explanatory verifiers can overcome the selection effect.

## Related Work & Insights
- **vs FrugalGPT / RouteLLM / DAAO**: Whereas existing LLM routing frameworks optimize cost across generative models facing the same query distribution, this work investigates routing from a fine-tuned discriminative encoder to generative verifiers, uncovering the selection effect that nullifies generative superiority on conditional slices.
- **vs BertMAS / MultiAgentESC**: Multi-agent architectures employ specialized roles and debate loops to boost accuracy at the expense of massive latency multiplication. This paper proves under rigorous controlled testing that such topologies actually degrade accuracy on uncertain slices (MultiAgentESC scores 0.314 on the slice, trailing the base encoder by 27.2%).
- **vs SelectiveNet / Model Cascading**: Traditional cascading assumes downstream verifiers maintain monotonic accuracy advantages across all subsets. This work demonstrates that on data governed by intrinsic human subjectivity, primary and secondary errors become strongly collinear.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a rigorous decision-theoretic formulation exposing the selection effect in cascade pipelines, delivering a crucial negative result.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Exceptional empirical rigor across 4 datasets, 3 random seeds, 7 verifier types, 6 alternative gates, and a 100× parameter scale ladder with Stouffer-McNemar statistical tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Flawless logical progression, pristine mathematical formulations, and exhaustive ablation design.
- Value: ⭐⭐⭐⭐⭐ Delivers vital empirical discipline to the multi-agent literature, demonstrating when expensive LLM verification should be replaced with simple conformal abstention.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Why LLM Web Agents Fail: A Hierarchical Planning Perspective](../../ACL2026/llm_agent/why_do_llm-based_web_agents_fail_a_hierarchical_planning_perspective.md)
- [\[NeurIPS 2026\] When and Why Does Multi-Agent Debate Fail and Does It Really Underperform?](../../NeurIPS2026/llm_agent/when_and_why_does_multi_agent_debate_fail_and_does_it_really_underperform.md)

</div>

<!-- RELATED:END -->

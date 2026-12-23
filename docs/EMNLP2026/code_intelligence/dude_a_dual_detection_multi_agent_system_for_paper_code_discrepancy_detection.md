---
title: >-
  [Paper Note] Dude: A Dual-Detection Multi-Agent System for Paper-Code Discrepancy Detection
description: >-
  [EMNLP 2026][Code Intelligence][paper-code discrepancy detection] Addressing the poor recall (46%–58%) of single-agent LLMs caused by limited context windows and one-sided detection, Dude introduces the first dual-detection multi-agent framework. By integrating a granularity-aligned negotiation mechanism to eliminate over-interpretation and a two-stage salience filtering module to suppress over-reporting of trivial code, Dude achieves up to an 18.7% F1 improvement on the SciC…
tags:
  - "EMNLP 2026"
  - "Code Intelligence"
  - "paper-code discrepancy detection"
  - "large language model multi-agent"
  - "granularity-aligned negotiation"
  - "salience filtering"
  - "research reproducibility"
content_hash: eedffce12d03b43d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/code_intelligence/dude_a_dual_detection_multi_agent_system_for_paper_code_discrepancy_detection/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/code_intelligence/dude_a_dual_detection_multi_agent_system_for_paper_code_discrepancy_detection/) for clean math rendering, diagrams, and cross-venue search.

# Dude: A Dual-Detection Multi-Agent System for Paper-Code Discrepancy Detection

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1017/)  
**Code**: [https://github.com/VinnyLiu0817/Dude](https://github.com/VinnyLiu0817/Dude)  
**Area**: Code Intelligence  
**Keywords**: paper-code discrepancy detection, large language model multi-agent, granularity-aligned negotiation, salience filtering, research reproducibility  
**Web**: [https://en.papernotes.org/EMNLP2026/code_intelligence/dude_a_dual_detection_multi_agent_system_for_paper_code_discrepancy_detection/](https://en.papernotes.org/EMNLP2026/code_intelligence/dude_a_dual_detection_multi_agent_system_for_paper_code_discrepancy_detection/)  

## TL;DR
Addressing the poor recall (46%–58%) of single-agent LLMs caused by limited context windows and one-sided detection, Dude introduces the first dual-detection multi-agent framework. By integrating a granularity-aligned negotiation mechanism to eliminate over-interpretation and a two-stage salience filtering module to suppress over-reporting of trivial code, Dude achieves up to an 18.7% F1 improvement on the SciCoQA benchmark.

## Background & Motivation
The explosion in academic paper submissions across AI conferences has outpaced human reviewers' capacity to thoroughly inspect open-source codebases against paper claims during tight peer-review cycles. Unchecked inconsistencies between claims in manuscripts and actual code implementations—such as claiming L2 regularization while implementing L1 norm, claiming batch normalization when it is omitted, or hiding unmentioned heavy augmentations—severely undermine research reproducibility and scientific credibility. Although automated discrepancy detection using Large Language Models (LLMs) has emerged as an attractive frontier, existing single-agent LLM systems exhibit unacceptably low recall, with leading backbones capturing only 46%–58% of discrepancies on the real-world SciCoQA dataset.

This fundamental bottleneck stems from two architectural limitations of the single-agent paradigm. First, the limited context window restricts an LLM from jointly performing deep, long-horizon reasoning across dozens of manuscript pages and sprawling software repositories. Second, and more critically, single agents inherently rely on paper-oriented detection: they extract research claims from the manuscript and search the repository for matching implementations. While effective at spotting explicit paper-code conflicts and code omissions, this one-way scan is blind to "paper omissions"—undocumented implementation details, ad-hoc hacks, and silent deviations that exist purely within the code and are never mentioned in the text.

However, naively assigning dual-detection subtasks to multiple agents triggers severe false positives due to the fundamental "granularity asymmetry" between natural paper language and concrete code implementations. In paper-oriented detection, high-level and condensed paper claims leave multiple valid implementation paths; code-verifying agents tend to over-interpret these abstract statements, assuming their own imagined implementations are hard claims, and falsely flag discrepancies when the authors simply chose a different valid implementation. Conversely, in code-oriented detection, code is concrete and fine-grained; extracting all unmentioned implementations overwhelms the system with trivial engineering scaffolding (e.g., logging, environment setup, cache clearing), causing rampant over-reporting. **Core idea: decouple paper-oriented and code-oriented auditing into a multi-agent dual-detection workflow, incorporating a checklist-guided granularity-aligned negotiation mechanism to eliminate over-interpretation and a two-stage salience-filtering pipeline to suppress over-reporting of trivial code.**

## Method

### Overall Architecture
Dude decomposes the complex discrepancy auditing task into three consecutive stages: Paper-oriented Discrepancy Detection, Code-oriented Discrepancy Detection, and Discrepancy Report Generation. The system orchestrates seven specialized agents: Paper Claimer ($A_{pc}$), Code Verifier ($A_{cv}$), Paper Negotiator ($A_{pn}$), Code Negotiator ($A_{cn}$), Code Claimer ($A_{cc}$), Paper Verifier ($A_{pv}$), and a centralized Orchestrator ($A_O$). All inter-agent communication is conducted strictly through structured JSON files, preventing conversational bloat and minimizing token overhead.

In the paper-oriented phase, $A_{pc}$ extracts atomic claims from manuscript $P$, calling web search tools when external dependencies are referenced, while $A_{cv}$ searches the codebase $C$ to produce initial matches and explanations. When over-interpretation is detected, $A_{pn}$ and $A_{cn}$ negotiate over a dynamic checklist to align granularities. In the code-oriented phase, $A_{cc}$ references existing paper claims to avoid duplication and extracts salient implementation details guided by domain anchors; $A_{pv}$ then filters out paper-irrelevant code details based on scientific relevance. Finally, $A_O$ aggregates both claim sets into structured discrepancy categories.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Inputs: Paper text P & Codebase repository C"] --> B["Stage 1: Paper-oriented Claim Extraction & External Search<br/>Paper Claimer parses 6 categories & fetches external context"]
    B --> C["Stage 2: Code Retrieval & Initial Consistency Verification<br/>Code Verifier locates code & outputs initial match/explanation"]
    C --> D["Stage 3: Granularity-aligned Negotiation against Checklist<br/>Paper & Code Negotiators iteratively resolve over-interpretation"]
    D --> E["Stage 4: Two-stage Anchor-guided & Relevance Salience Filtering<br/>Code Claimer anchors extraction & Paper Verifier filters trivial code"]
    E --> F["Stage 5: Dual-detection Consolidation & Report Generation<br/>Orchestrator maps outcomes into Conflict, Code/Paper Omission"]
```

### Key Designs

**1. External Knowledge-Augmented Atomic Claim Extraction: Resolving implicit dependencies and context dilution**

Academic papers frequently omit low-level implementation details by citing external baselines or shared configurations (e.g., "we follow the data split protocol of ResNet"). An auditor searching solely within the paper text would falsely flag such statements as ungrounded or contradictory. To resolve this, the Paper Claimer agent $A_{pc}$ parses paper $P$ into verifiable claims $D_i$. When a claim references external frameworks, datasets, or hyperparameters, $A_{pc}$ triggers external web retrieval tools $T_w = \{\text{WebSearch}, \text{WebFetch}\}$ to augment the claim description with external factual knowledge:

$$D_i = A_{pc}(P, K_{ext}^i), \quad K_{ext}^i = T_w(P, D_i)$$

Claims are strictly partitioned across six core categories: Algorithm, Model, Loss, Evaluation, Data, and Training. Complex, compound statements are rigorously atomized into single verifiable units to prevent multi-concept confusion.

**2. Granularity-Aligned Negotiation: Eliminating false positives from code-side over-interpretation**

Because natural paper text is condensed and leaves open multiple valid programming implementations, the Code Verifier $A_{cv}$ is prone to unjustified extrapolation. Dude counters this by establishing an iterative, checklist-governed negotiation loop between $A_{pn}$ and $A_{cn}$, overseen by Orchestrator $A_O$. $A_O$ initializes a checklist $L = \{L_i\}_{i=1}^{N_p}$ marking every claim's explanation $E_i$ as $\text{valid}$ (accurate, grounded) or $\text{invalid}$ (contains unsupported extrapolation).

In negotiation round $j$, Paper Negotiator $A_{pn}$ inspects invalid explanations against the manuscript text and refines the claim description:

$$D_i^{j+1} = A_{pn}(D_i^j, E_i^j, P)$$

Code Negotiator $A_{cn}$ then re-examines the codebase using the sharpened, grounded description and updates the verification state and explanation:

$$(M_i^{j+1}, E_i^{j+1}) = A_{cn}(D_i^{j+1}, I_i^{j+1})$$

The loop terminates once all claims satisfy $L_i = \text{valid}$ or when reaching the maximum rounds $r=2$, successfully filtering out hallucinations without sacrificing genuine discrepancy signals.

**3. Two-Stage Salience Filtering: Suppressing over-reporting of non-salient engineering implementations**

To discover silent paper omissions without being swamped by hundreds of auxiliary code snippets (such as GPU memory clears, exception handling, and logging), Dude implements a two-stage filtering pipeline combining domain anchors with contextual paper relevance.

In the first stage, **Anchor-guided Salience Filtering**, Code Claimer $A_{cc}$ inspects the repository using domain-specific category anchors $K_a$. These anchors steer attention toward core logic branches, numerical stabilization hooks, customized activation/normalization layers, composite regularization loss terms, non-standard metric filtering, and destructive data augmentation pipelines. Crucially, $A_{cc}$ inspects the previously established paper-claim set $R_p$ beforehand, directly excluding code regions already accounted for.

In the second stage, **Relevance-based Salience Filtering**, Paper Verifier $A_{pv}$ evaluates the candidate code implementation $I_i$ against the manuscript's core research claims:

$$D_i = f_{\text{filter}}(A_{pv}, P, I_i)$$

If a code mechanism (e.g., INT8 quantization) represents a primary innovation in a compression paper, it is retained; if the identical code appears merely as execution scaffolding in an architecture paper, $A_{pv}$ discards it as non-salient, preventing trivial false alarms.

**4. Tripartite Discrepancy Formulation: Rigorous mapping of dual verification outcomes**

In the synthesis stage, Orchestrator $A_O$ unifies paper-oriented claims $R_p$ and code-oriented claims $R_c$. For every claim, the matching status $M_i \in \{\text{matched}, \text{partial}, \text{mismatch}, \text{unfound}\}$ and originating source $O_i \in \{p, c\}$ are mapped into a final standardized discrepancy type $t_i$:

$$t_i = \begin{cases} \text{Paper-Code Conflict}, & M_i \in \{\text{partial}, \text{mismatch}\} \\ \text{Paper-omission}, & M_i = \text{unfound} \land O_i = c \\ \text{Code-omission}, & M_i = \text{unfound} \land O_i = p \end{cases}$$

All verified $\text{matched}$ items are safely excluded, yielding a clean, actionable audit report.

### A Worked Example
Consider a representative case involving regularization in an image classification paper:
1. **Paper Claim Extraction**: $A_{pc}$ extracts: *"The overall loss incorporates classification loss and weight decay regularization."*
2. **Initial Verification & Over-interpretation**: In `loss.py`, $A_{cv}$ locates `loss = ce_loss + 1e-4 * torch.norm(weights, p=1)`. $A_{cv}$ marks this as `mismatch`, explaining: *"The paper states weight decay, which standardly implies L2 regularization; however, the code implements L1 regularization."*
3. **Paper Negotiator Intervention**: $A_{pn}$ consults the paper context and finds a sentence in the implementation appendix: *"We impose sparsity via an L1 norm penalty on weights."* $A_{pn}$ flags $A_{cv}$'s explanation as an over-interpretation that assumed L2 norm without textual backing, marks the item `invalid`, and updates the claim description to explicitly specify L1-norm sparsity regularization.
4. **Code Negotiator Re-evaluation**: $A_{cn}$ re-inspects `loss.py` with the updated description, confirms `p=1` aligns perfectly with the clarified description, and updates the status to `matched`, preventing a false-positive conflict report.
5. **Code-Side Detection & Filtering**: Simultaneously, $A_{cc}$ observes an unmentioned Gaussian noise transform in `data_loader.py`. $A_{pv}$ inspects the paper and finds it was only called in an unreferenced script `eval_demo.py` for visualization; $A_{pv}$ filters it out via relevance filtering, avoiding an erroneous paper-omission report.

## Key Experimental Results

### Main Results
On the SciCoQA benchmark evaluated via Gemini-3.1 Pro as LLM-as-a-Judge, Dude demonstrates substantial gains across both closed-source (GPT-5.4) and open-source (DeepSeek-V4) model backbones, outperforming both single-agent and multi-agent baselines while maintaining strict token efficiency.

| Backbone | Method | Recall | Gain (ΔR) | Precision | Gain (ΔP) | F1 Score | Gain (ΔF1) | Token Usage | Overhead (ΔToken) |
|---|---|---|---|---|---|---|---|---|---|
| **GPT-5.4-xhigh** | Single-LM | 58.70% | – | 91.53% | – | 71.52% | – | 0.71M | – |
| | Prompt-LM | 64.13% | +5.43% | 84.29% | -7.24% | 72.84% | +1.32% | 0.75M | +5.63% |
| | Vanilla-MA | 75.00% | +16.30% | 74.19% | -17.33% | 74.59% | +3.07% | 1.04M | +46.48% |
| | MAD | 59.78% | +1.09% | 93.22% | +1.69% | 72.85% | +1.32% | 1.28M | +80.28% |
| | **Dude (Ours)** | **80.43%** | **+21.74%** | **93.67%** | **+2.15%** | **86.55%** | **+15.03%** | **0.76M** | **+7.04%** |
| **DeepSeekV4-Pro-Max** | Single-LM | 52.17% | – | 84.21% | – | 64.43% | – | 0.49M | – |
| | Prompt-LM | 64.13% | +11.96% | 77.63% | -6.58% | 70.24% | +5.81% | 0.59M | +20.41% |
| | Vanilla-MA | 73.91% | +21.74% | 76.40% | -7.81% | 75.14% | +10.71% | 0.91M | +85.71% |
| | MAD | 67.39% | +15.22% | 80.52% | -3.69% | 73.37% | +8.94% | 0.95M | +93.87% |
| | **Dude (Ours)** | **75.00%** | **+22.83%** | **93.24%** | **+9.03%** | **83.13%** | **+18.70%** | **0.60M** | **+22.49%** |

On 20 newly published real-world paper-code pairs from ICML 2025 and ICLR 2026 (comprising 55 verified discrepancies), Dude (GPT-5.4) identifies 45 valid discrepancies with only 3 invalid reports, achieving 93.75% precision, 81.82% recall, and 87.38% F1. In contrast, Vanilla-MA outputs 21 invalid reports alongside 46 valid ones, dragging precision down to 68.66%.

### Ablation Study
The systematic ablation across both GPT-5.4 and DeepSeek-V4 validates the indispensable contributions of both the negotiation mechanism and the two-stage salience-filtering module:

| Model Setting | Configuration | Recall | Gain (ΔR) | Precision | Gain (ΔP) | F1 Score | Gain (ΔF1) |
|---|---|---|---|---|---|---|---|
| **GPT-5.4-xhigh** | Dude (Full model) | 80.43% | – | 93.67% | – | 86.55% | – |
| | w/o Negotiation | 75.00% | -5.43% | 87.34% | -6.33% | 80.70% | -5.85% |
| | w/o Saliency-Filtering | 81.52% | +1.09% | 74.26% | **-19.41%** | 77.72% | **-8.83%** |
| **DeepSeekV4-Pro-Max** | Dude (Full model) | 75.00% | – | 93.24% | – | 83.13% | – |
| | w/o Negotiation | 70.65% | -4.35% | 90.28% | -2.96% | 79.27% | -3.86% |
| | w/o Saliency-Filtering | 76.09% | +1.09% | 81.40% | **-11.84%** | 78.65% | **-4.48%** |

### Key Findings
1. **Salience filtering guards against catastrophic precision collapse**: Removing salience filtering increases recall negligibly (+1.09%) while precipitating a severe collapse in precision (dropping 19.41% on GPT-5.4 and 11.84% on DeepSeek-V4), yielding the largest overall F1 degradation (-8.83%).
2. **Negotiation bridges cross-modal granularity asymmetry**: Removing the negotiation loop causes both recall (-4.35% to -5.43%) and precision (-2.96% to -6.33%) to deteriorate, confirming that multi-turn alignment is essential to resolve over-interpretation.
3. **Paper omissions see the largest recall leap**: In category-wise recall analysis, Dude outperforms Single-LM on paper-code conflict (+19.1%) and code omission (+20.2%), but delivers an extraordinary +28.5% average gain on paper omissions (reaching 83.3% recall vs. 54.3% for Single-LM with GPT-5.4).
4. **Token footprint is exceptionally lean**: By communicating strictly through JSON files and caching search traces, Dude consumes only 0.76M tokens (+7.04% over Single-LM), in contrast to Vanilla-MA (+46.48%) and MAD (+80.28%).
5. **Negotiation saturates at round $r=2$**: Performance climbs monotonically with negotiation rounds and plateaus at $r=2$, demonstrating that most semantic misunderstandings are resolved within two dialogue turns.

## Highlights & Insights
- **Dual-direction closed loop**: Re-architects automated paper auditing from unidirectional text-to-code matching into an asymmetric, dual-directional paradigm, eliminating structural blind spots for hidden code hacks.
- **Root-cause taxonomy of agent errors**: Clearly attributes multi-agent audit degradation to two specific phenomena: over-interpretation (driven by natural language abstraction) and over-reporting (driven by code granularity), proposing tailored mitigation modules for both.
- **Robustness under heterogeneous backbones**: Cross-model evaluations demonstrate that pairing distinct LLMs on the paper-side and code-side maintains top-tier F1 scores (>91%), with paper-side agent strength serving as the dominant driver of overall accuracy.

## Limitations & Future Work
- **Blindness to implicit numerical constraints**: False negatives persist when inconsistencies are embedded implicitly in mathematical transformations—such as restricting an unbounded MLP output to $(0, 1)$ via an unmentioned Sigmoid activation—which require deeper dynamic code execution or symbolic reasoning to catch.
- **Confounding demonstration scripts**: Repositories containing `.ipynb` tutorial or demonstration notebooks with casual, single-trial parameters can mislead agents into treating them as canonical training implementations, generating false alarms.
- **Future directions**: Integrating sandboxed dynamic execution, automated test generation, and AST-level symbolic checks to complement static LLM audit passes.

## Related Work & Insights
- **vs. SciCoQA / Single-LM (Baumgärtner & Gurevych, 2026)**: SciCoQA pioneered paper-code consistency evaluation using single-agent prompting; Dude breaks through the single-agent recall ceiling (58.7% -> 80.4%) by pioneering multi-agent dual detection.
- **vs. Multi-Agent Debate (Liang et al., 2024)**: Open-ended multi-agent debate inflates token usage by over 80% while frequently meandering on superficial details; Dude's structured, checklist-based negotiation achieves superior precision with only a 7% token overhead.
- **vs. BioCon (Xu et al., 2026)**: While BioCon inspects domain-specific gaps in bioinformatics software with single-agent models, Dude provides an extensible, domain-general multi-agent framework across machine learning and natural language processing.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the first dual-detection multi-agent framework for paper-code audit and resolves the fundamental granularity asymmetry problem.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested across SciCoQA and 20 recent top-tier conference codebases, with comprehensive ablations, token profiling, and human-judge agreement checks.
- Writing Quality: ⭐⭐⭐⭐⭐ Cohesive narrative, formal mathematical problem definitions, and transparent prompt architectures.
- Value: ⭐⭐⭐⭐⭐ Highly actionable system offering immediate utility for peer-review assistance, reproducibility audits, and open-source scientific hygiene.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] SciCoQA: Quality Assurance for Scientific Paper–Code Alignment](../../ACL2026/code_intelligence/scicoqa_quality_assurance_for_scientific_paper--code_alignment.md)
- [\[EMNLP 2026\] VectorGym: A Multi-Task Benchmark for SVG Code Generation, Sketching and Editing](vectorgym_a_multi_task_benchmark_for_svg_code_generation_sketching_and_editing.md)

</div>

<!-- RELATED:END -->

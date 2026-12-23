---
title: >-
  [Paper Note] Dude: A Dual-Detection Multi-Agent System for Paper-Code Discrepancy Detection
description: >-
  [EMNLP 2026][LLM Agent][Code Verification] Dude introduces the first dual-detection multi-agent framework for paper-code discrepancy detection. By decomposing the audit pipeline into paper-oriented and code-oriented streams, incorporating a checklist-driven negotiation mechanism to counter over-interpretation, and deploying a two-stage salience-filtering module to curb over-reporting, Dude boosts recall by up to 22.8% and F1 by 18.7% while maintaining over 93% precision.
tags:
  - "EMNLP 2026"
  - "LLM Agent"
  - "Paper-Code Discrepancy"
  - "Multi-Agent Collaboration"
  - "Granularity Negotiation"
  - "Salience Filtering"
date: 2026-11-10
content_hash: 2bb337b67646fb6a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/dude_a_dual_detection_multi_agent_system_for_paper_review_generation_an/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/dude_a_dual_detection_multi_agent_system_for_paper_review_generation_an/) for clean math rendering, diagrams, and cross-venue search.

# Dude: A Dual-Detection Multi-Agent System for Paper-Code Discrepancy Detection

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1017/)  
**Code**: [https://github.com/VinnyLiu0817/Dude](https://github.com/VinnyLiu0817/Dude)  
**Area**: LLM Agent  
**Keywords**: Paper-Code Discrepancy Detection, Multi-Agent Collaboration, Dual-Detection Pipeline, Granularity-Aligned Negotiation, Salience Filtering  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/dude_a_dual_detection_multi_agent_system_for_paper_review_generation_an/](https://en.papernotes.org/EMNLP2026/llm_agent/dude_a_dual_detection_multi_agent_system_for_paper_review_generation_an/)  

## TL;DR
Dude is the first dual-detection multi-agent system designed for automated paper-code discrepancy auditing, resolving the chronic blind spot of single-agent models toward paper omissions and mitigating the precision collapse of naive multi-agent setups through checklist-guided negotiation and two-stage salience filtering, attaining an 86.55% F1 score on SciCoQA with over 93% precision.

## Background & Motivation

Ensuring absolute fidelity and consistency between peer-reviewed scientific manuscripts and their companion open-source code repositories is the linchpin of scientific credibility, reproducible experimentation, and technological progress. However, as exponential surges in submissions overwhelm top-tier AI and NLP conferences, human peer reviewers face severe cognitive overload within strict evaluation timelines, making exhaustive manual audits of code implementations versus manuscript claims virtually intractable. While harnessing large language models (LLMs) to automate discrepancy verification has emerged as a promising frontier, existing paradigms predominantly rely on monolithic single-agent systems. Constrained by finite context windows, a single LLM struggles to reason simultaneously across lengthy scientific prose and multi-file codebases. More critically, single-agent models inherently default to a "paper-oriented" unilateral workflow—extracting claims from the paper text and searching the codebase for implementation matches. While competent at detecting explicit contradictions (paper-code conflicts) or missing modules (code omissions), this one-sided detection is fundamentally incapable of spotting "paper omissions"—salient algorithmic components or tricks implemented in the repository that are entirely concealed from the manuscript—causing top models on the real-world SciCoQA benchmark to stall at an inferior recall of only 46% to 58.70%.

To bypass the context bottlenecks and unilateral blind spots of single LLMs, decomposing the verification task into specialized agents that execute bidirectional detection (Vanilla-MA)—running both paper-to-code and code-to-paper search—appears to be a natural remedy. Nevertheless, empirical investigation reveals that naive multi-agent decomposition triggers a catastrophic collapse in audit precision: while recall climbs by 16.30%, precision tumbles by 17.34% (dropping from 91.53% down to 74.19%), yielding an unacceptable barrage of false-positive alarms. The foundational cause of this precision penalty lies in the pervasive "granularity asymmetry" separating the abstract, high-level natural language of academic prose from the concrete, low-level syntax of executable source code. This asymmetry breeds two distinct pathologies across the dual pipelines: in paper-oriented detection, condensed claims naturally permit multiple valid engineering realizations, causing code verifiers to over-interpret high-level statements and falsely report discrepancies when the repository adopts an unstated yet legitimate design variant; in code-oriented detection, codebases abound with environment setup, logging, and boilerplate scaffolding, tempting naive code claimers to over-report peripheral engineering artifacts as unmentioned research contributions.

The fundamental tension therefore boils down to overcoming the false-negative vulnerability of unilateral single-agent auditing without succumbing to the false-positive explosion inherent in unconstrained bidirectional multi-agent systems. Resolving this requires establishing adaptive cross-modal semantic grounding and dynamic significance gating across the agent boundaries—granting paper-side agents explicit authority to counteract speculative code interpretations, while enforcing rigorous domain-informed salience thresholds on code-side claim mining. **Core idea: Build Dude, a dual-detection multi-agent framework comprising claimer, verifier, negotiator, and orchestrator agents, which sweeps both paper-oriented and code-oriented pipelines to eliminate paper-omission blind spots, while deploying a checklist-driven granularity-aligned negotiation loop to neutralize over-interpretation and a two-stage salience filter to suppress peripheral code false alarms, achieving simultaneous high recall and high precision with minimal token overhead.**

## Method

### Overall Architecture
Dude formalizes the paper-code discrepancy detection task as an end-to-end multi-agent cooperative reasoning problem $Y = \mathcal{M}(P, C)$, where $P$ represents the input paper manuscript, $C$ denotes the associated code repository, and $Y$ constitutes the final structured discrepancy audit report. The architecture partitions the cognitive workflow into three consecutive operational stages: Paper-oriented Discrepancy Detection, Code-oriented Discrepancy Detection, and Discrepancy Report Generation. The system orchestrates four specialized agent roles equipped with targeted role prompts: Claimer agents ($A_{pc}, A_{cc}$) tasked with atomic claim extraction, Verifier agents ($A_{cv}, A_{pv}$) responsible for cross-modal consistency checking, Negotiator agents ($A_{pn}, A_{cn}$) dedicated to resolving interpretative divergence, and an Orchestrator agent ($A_O$) governing the finite-state execution graph and schema validation. All agent interactions strictly eschew unstructured conversational chatter, exchanging compact JSON payloads encompassing claim definitions, code spans, causality rationales, and audit checklists to maintain rigorous audit transparency while minimizing token overhead.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Paper Manuscript P + Code Repository C"] --> B["Dual-Detection Cooperative Architecture<br/>Decouple bidirectional paper-to-code & code-to-paper pipelines"]
    B --> C["Granularity-Aligned Negotiation<br/>Checklist-driven multi-round dialogue to reconcile interpretations"]
    C --> D["Two-Stage Salience Filtering<br/>Domain-anchor extraction + paper-relevance contextual gating"]
    D --> E["Multi-Source Discrepancy Consolidation<br/>Deterministically map match states & origin flags to taxonomy"]
    E --> F["Structured Discrepancy Audit Report Y"]
```

### Key Designs

**1. Dual-Detection Cooperative Architecture: Unilateral search misses hidden defects -> Decouple bidirectional paper-to-code and code-to-paper pathways -> Expose unmentioned omissions while avoiding context overload**

Monolithic single-agent auditing relies exclusively on a top-down paper-to-code search, missing over 70% of implicit paper omissions where source code embeds critical algorithmic behaviors never mentioned in the text. Dude addresses this by establishing two decoupled, symmetric processing streams. In paper-oriented detection, the paper claimer $A_{pc}$ extracts atomic verifiable claims $D_i$ organized across 6 core categories (Algorithm, Model, Loss, Evaluation, Data, Training); if claims reference external protocols (e.g., benchmark splits), $A_{pc}$ leverages WebSearch and WebFetch tools to inject external context $K_{ext}$ into description $D_i$. The code verifier $A_{cv}$ then inspects repository $C$ via code navigation primitives $T_c = \{\text{grep}, \text{glob}, \text{read}\}$ to locate code implementations $I_i$, producing an initial match label $M_i \in \{\text{matched}, \text{partial}, \text{mismatch}, \text{unfound}\}$ alongside explanation $E_i$. Concurrently, in code-oriented detection, the code claimer $A_{cc}$ conducts reverse inspection of $C$ to extract significant code behaviors $I_i$, which are subsequently examined against manuscript $P$ by paper verifier $A_{pv}$. This bidirectional division of labor offloads context window pressure from individual models while systematically closing the structural blind spot of unilateral auditing.

**2. Granularity-Aligned Negotiation: Abstract prose triggers speculative code over-interpretation -> Checklist-guided iterative refinement -> Eliminate false-positive conflict reports**

Because scientific prose is naturally condensed and abstracts away low-level implementation choices, the code verifier $A_{cv}$ frequently over-interprets high-level descriptions, misinterpreting its own subjective assumptions as ground truth and falsely flagging valid alternative code implementations as discrepancies. Dude counteracts this via a closed-loop, checklist-guided negotiation protocol among the paper negotiator $A_{pn}$, code negotiator $A_{cn}$, and orchestrator $A_O$. The orchestrator initializes an audit checklist $L = \{L_i\}_{i=1}^{N_p}$ where each claim status begins as `invalid`. At negotiation round $j$, $A_{pn}$ inspects explanation $E_i^j$ against paper text $P$: if the explanation contains unsupported extrapolations, $A_{pn}$ keeps the status `invalid` and rewrites description $D_i^{j+1}$ with explicit grounding constraints; subsequently, $A_{cn}$ re-examines code implementation $I_i^{j+1}$ under the sharpened description, updating the matching state $M_i^{j+1}$ and refining rationale $E_i^{j+1}$. The loop terminates when all claims achieve `valid` status or the iteration cap $r=2$ is reached, effectively empowering the paper-side agent to rein in code-side hallucinations.

**3. Two-Stage Salience Filtering: Peripheral code implementations trigger over-reporting -> Category-wise anchor guidance plus contribution relevance gating -> Suppress trivial false alarms**

Bottom-up code analysis routinely gets derailed by peripheral implementations—such as environment setups, exception handlers, and diagnostic logging—that are vital for execution but entirely tangential to scientific claims, plummeting code-oriented precision to 74.19% in naive multi-agent baselines. Dude introduces a two-stage gating mechanism to enforce strict academic significance. In the first stage (**Anchor-Guided Filtering**), code claimer $A_{cc}$ utilizes category-specific domain knowledge $K_a$ as retrieval anchors (e.g., monitoring dynamic weighting decay and tie-breaking fallbacks in Algorithms; inspecting non-linear activations, normalizations, and residual mixing in Models; tracking auxiliary objectives and regularization terms in Losses), bypassing non-essential boilerplate. In the second stage (**Relevance-Based Filtering**), paper verifier $A_{pv}$ dynamically evaluates whether an identified implementation relates directly to the core scientific claims of manuscript $P$ (e.g., INT8 quantization logic is paramount in a model compression submission but peripheral in an attention architecture paper). Non-salient engineering artifacts are discarded prior to claim verification, drastically elevating detection precision.

**4. Multi-Source Discrepancy Consolidation: Heterogeneous bidirectional claims create conflicting taxonomies -> Map origin tags and match statuses deterministically -> Generate comprehensive unified audit reports**

Merging diverse findings from paper-oriented claim set $R_p = \{R_i | O_i = p\}$ and code-oriented claim set $R_c = \{R_i | O_i = c\}$ without redundancy or categorization errors requires formal arbitration. Orchestrator agent $A_O$ deterministically maps findings based on matching state $M_i$ and origination indicator $O_i$:
$$t_i = \begin{cases} \text{Paper-Code Conflict}, & M_i \in \{\text{partial}, \text{mismatch}\} \\ \text{Paper-omission}, & M_i = \text{unfound} \land O_i = c \\ \text{Code-omission}, & M_i = \text{unfound} \land O_i = p \end{cases}$$
All claims marked `matched` are strictly excluded from the final discrepancy tally. For claims failing to locate corresponding entities (`unfound`), the system executes origin-directed categorization: if initiated from the paper ($O_i = p$), it documents an omitted implementation in code ("Code Omission"); if initiated from the repository ($O_i = c$), it flags an undisclosed significant implementation in the manuscript ("Paper Omission"). The aggregated findings form a standardized audit report $Y$ equipped with source citations, exact code line intervals, and structured causality rationales.

### Loss & Training
Dude is an entirely training-free, prompt-engineered multi-agent framework designed for inference-time cooperative reasoning, bypassing any model parameter fine-tuning or gradient optimization. Key execution strategies include:
- **Modular Framework Compatibility**: Built on top of Codex and OpenCode execution engines, allowing seamless deployment over diverse commercial and open-weights backbones including GPT-5.4, DeepSeek-V4-Pro-Max, Claude-4.6, Kimi-2.5, and GPT-5.5.
- **Sandboxed Tooling Interfaces**: Agents interact through strictly bounded interfaces. Paper-side agents utilize document extraction tools (MinerU, PyMuPDF) and controlled web retrieval $T_w$ (WebSearch, WebFetch); code-side agents rely on standard grep, glob, and file inspection primitives $T_c$.
- **Empirical Saturation Thresholding**: Negotiation rounds are bounded at a default limit $r=2$. Sensitivity analysis confirms that over 90% of cross-modal semantic discrepancies reach consensus within two interaction cycles; setting $r > 2$ plateaus in detection gain while needlessly burning token budget.
- **Token-Efficient Data Serialization**: Inter-agent communication relies strictly on structured JSON schemas, eliminating conversational boilerplate. Furthermore, the orchestrator maintains indexed caches of previously retrieved document passages and code segments, preventing redundant search cycles across agents.

## Key Experimental Results

Dude was rigorously evaluated on the sole publicly available paper-code discrepancy benchmark **SciCoQA** (providing fine-grained expert annotations of real-world discrepancies) as well as an author-curated evaluation set of **20 papers and codebases from top-tier venues (ICML 2025, ICLR 2026)**. Performance was benchmarked following the standardized LLM-as-a-Judge protocol using Gemini-3.1-Pro across Recall, Precision, F1 score, and overall Token consumption.

### Main Results

The table below presents the primary evaluation results on SciCoQA under GPT-5.4-xhigh and DeepSeek-V4-Pro-Max backbones, benchmarked against single-agent and multi-agent baselines (quoted directly from Table 2 of the paper):

| Backbone | Method | Recall ↑ | $\Delta R$ | Precision ↑ | $\Delta P$ | F1 ↑ | $\Delta F1$ | Token Usage ↓ | $\Delta \text{Token}$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GPT-5.4-xhigh** | Single-LM | 58.70% | – | 91.53% | – | 71.52% | – | 0.71M | – |
| | Prompt-LM | 64.13% | +5.43% | 84.29% | -7.24% | 72.84% | +1.32% | 0.75M | +5.63% |
| | Vanilla-MA | 75.00% | +16.30% | 74.19% | -17.33% | 74.59% | +3.07% | 1.04M | +46.48% |
| | MAD (Debate) | 59.78% | +1.09% | 93.22% | +1.69% | 72.85% | +1.32% | 1.28M | +80.28% |
| | **Dude (Ours)** | **80.43%** | **+21.74%** | **93.67%** | **+2.15%** | **86.55%** | **+15.03%** | **0.76M** | **+7.04%** |
| **DeepSeek-V4** | Single-LM | 52.17% | – | 84.21% | – | 64.43% | – | 0.49M | – |
| | Prompt-LM | 64.13% | +11.96% | 77.63% | -6.58% | 70.24% | +5.81% | 0.59M | +20.41% |
| | Vanilla-MA | 73.91% | +21.74% | 76.40% | -7.81% | 75.14% | +10.71% | 0.91M | +85.71% |
| | MAD (Debate) | 67.39% | +15.22% | 80.52% | -3.69% | 73.37% | +8.94% | 0.95M | +93.87% |
| | **Dude (Ours)** | **75.00%** | **+22.83%** | **93.24%** | **+9.03%** | **83.13%** | **+18.70%** | **0.60M** | **+22.49%** |

On the 20 real-world cutting-edge papers (Table 5 & Table 6 with 55 verified reference discrepancies), Dude successfully uncovered 45 valid discrepancies while generating only 3 invalid alarms (93.75% Precision, 81.82% Recall, 87.38% F1), whereas Vanilla-MA suffered 21 false alarms (68.66% Precision). Furthermore, under the latest GPT-5.5 backbone (Table 7), Dude advanced to 82.61% Recall, 96.20% Precision, and an 88.89% F1 score, demonstrating robust generalization across frontier models.

### Ablation Study

The ablation analysis isolates the individual contributions of the Granularity-Aligned Negotiation loop and the Two-Stage Salience Filtering module on SciCoQA (quoted directly from Table 4 of the paper):

| Model Backbone | Configuration | Recall ↑ | $\Delta R$ | Precision ↑ | $\Delta P$ | F1 ↑ | $\Delta F1$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GPT-5.4-xhigh** | Dude w/o Negotiation | 75.00% | -5.43% | 87.34% | -6.33% | 80.70% | -5.85% |
| | Dude w/o Salience-Filtering | 81.52% | +1.09% | 74.26% | **-19.41%** | 77.72% | **-8.83%** |
| | **Dude (Full System)** | **80.43%** | – | **93.67%** | – | **86.55%** | – |
| **DeepSeek-V4** | Dude w/o Negotiation | 70.65% | -4.35% | 90.28% | -2.96% | 79.27% | -3.86% |
| | Dude w/o Salience-Filtering | 76.09% | +1.09% | 81.40% | **-11.84%** | 78.65% | **-4.48%** |
| | **Dude (Full System)** | **75.00%** | – | **93.24%** | – | **83.13%** | – |

### Key Findings
- **Salience filtering provides indispensable precision preservation**: Removing the salience-filtering mechanism triggers a staggering 19.41% drop in precision under GPT-5.4 (plummeting to 74.26%), proving that unconstrained bottom-up code mining inevitably swamps the audit report with trivial engineering noise.
- **Negotiation aligns both recall and precision**: Disabling negotiation impairs precision (-6.33%) and degrades recall (-5.43%), demonstrating that multi-round semantic reconciliation not only purges over-interpretative false alarms but also helps agents correctly identify true discrepancies that were initially obscured by semantic misunderstandings.
- **Decisive breakthrough on paper omissions**: Breakdown analysis across error categories (Figure 3) reveals that Dude achieves its most dramatic recall improvement on paper omissions (averaging +28.5% across backbones, reaching 83.3% on GPT-5.4 vs. 58.7% for Single-LM), fundamentally dismantling the blind spot of one-sided auditing.
- **Paper-side agent capability dictates overall ceiling**: In heterogeneous LLM experiments (Table 3), deploying the stronger reasoning model (GPT-5.4) on the paper side while using DeepSeek-V4 on the code side achieved an F1 of 0.9367, whereas reversing the configuration yielded 0.9114, confirming that contextual paper comprehension and negotiation feedback are the primary drivers of audit fidelity.
- **Token consumption is dominated by paper claim extraction**: Breakdown analysis (Figure 5 & 6) indicates that paper-oriented detection accounts for 73.42% of total token usage, with the Paper Claimer agent alone consuming 25.03% due to processing lengthy manuscripts and querying external references via WebFetch. Despite this, Dude's structured JSON communication restricts total overhead to just +7.04% over Single-LM, drastically undercutting Vanilla-MA (+46.48%) and MAD (+80.28%).

## Highlights & Insights
- **Root-Cause Diagnosis of Cross-Modal Granularity Asymmetry**: The paper brilliantly pinpoints why naive multi-agent architectures suffer precision collapse in code auditing, formalizing the dual hazards of top-down over-interpretation and bottom-up over-reporting.
- **Checklist-Guided Asymmetric Negotiation**: Rather than resorting to open-ended, hallucinatory multi-agent debate, Dude institutes a pragmatic, stateful checklist mechanism with a hard early-stopping horizon ($r=2$), maximizing semantic alignment efficiency.
- **Hybrid Static-Dynamic Salience Gating**: Combining static domain knowledge anchors with dynamic paper-contribution relevance checks offers a robust blueprint for filtering noise in large-scale code-to-text verification tasks across software engineering.

## Limitations & Future Work
- **Higher Token Footprint Relative to Monolithic LLMs**: Although far more efficient than competing multi-agent systems, Dude still incurs a 7% to 22% token premium over single-turn Single-LM, which can aggregate into noticeable API expenses during mass conference triage.
- **Vulnerability to Implicit Mathematical and Numeric Inconsistencies**: As demonstrated in the authors' failure analysis, when a repository implicitly restricts output bounds via a Sigmoid activation $(0, 1)$ while the manuscript specifies an unbounded MLP, Dude fails to trigger an alarm because the conflict requires deep numerical abstraction rather than structural or keyword mapping.
- **False Alarms from Ambiguous Demonstration Scripts**: Undocumented Jupyter Notebooks (`.ipynb`) containing toy test runs or un-averaged single-trial configurations are occasionally misclassified by Dude as primary implementations, generating false parameter conflict reports.

## Related Work & Insights
- **vs. SciCoQA (Baumgärtner & Gurevych, 2026)**: SciCoQA pioneered paper-code consistency benchmarking but restricted its experimental paradigm to unilateral single-agent prompting, suffering from low recall and paper-omission blind spots. Dude establishes the first comprehensive bidirectional multi-agent system, lifting benchmark F1 from 71.52% to 86.55%.
- **vs. Multi-Agent Debate (MAD, Liang et al., 2024)**: Generic debate frameworks encourage symmetric, unstructured back-and-forth arguments that explode token consumption (+80.28%) and frequently converge on hallucinations. Dude replaces unconstrained debate with structured checklist arbitration, outperforming MAD by over 13.7% in F1 at nearly half the token cost.
- **vs. BioCon (Xu et al., 2026)**: BioCon addresses software-paper inconsistencies specifically in bioinformatics using single-agent heuristics. Dude provides a universally generalizable, domain-agnostic bidirectional framework suited for general AI and computer science venues.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates granularity asymmetry in paper-code auditing and designs an elegant checklist-negotiation and dual-stage filtering pipeline.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across SciCoQA and 20 recent ICML/ICLR papers spanning five leading LLM backbones with thorough ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crystal-clear motivation, impeccable mathematical framing, elegant diagrams, and dense, highly informative empirical reporting.
- Value: ⭐⭐⭐⭐⭐ Directly targets the critical crisis in peer review scalability and scientific reproducibility, offering high practical utility for conference organizers and researchers alike.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Agent4FaceForgery: Multi-Agent LLM Framework for Realistic Face Forgery Detection](../../CVPR2026/llm_agent/agent4faceforgery_multi-agent_llm_framework_for_realistic_face_forgery_detection.md)

</div>

<!-- RELATED:END -->

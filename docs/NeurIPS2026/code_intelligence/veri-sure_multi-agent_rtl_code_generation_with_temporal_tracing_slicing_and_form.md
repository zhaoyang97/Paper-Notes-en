---
title: >-
  [Paper Note] Veri-Sure: Multi-Agent RTL Code Generation with Temporal Tracing, Slicing and Formal Verification
description: >-
  [NeurIPS 2026][Code Intelligence][RTL Generation] Veri-Sure establishes a design contract, trace-driven temporal analysis, dependency slicing patching, and dual formal verification to achieve 93.30% Pass@1.
tags:
  - Code Intelligence
  - Code Intelligence
  - RTL Generation
  - Multi-Agent System
  - Formal Verification
date: 2026-10-27
content_hash: 7a611cbe776c1c5f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/code_intelligence/veri-sure_multi-agent_rtl_code_generation_with_temporal_tracing_slicing_and_form/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/code_intelligence/veri-sure_multi-agent_rtl_code_generation_with_temporal_tracing_slicing_and_form/) for clean math rendering, diagrams, and cross-venue search.

# Veri-Sure: Multi-Agent RTL Code Generation with Temporal Tracing, Slicing and Formal Verification

**Conference**: NeurIPS 2026  
**arXiv**: [2601.19747](https://arxiv.org/abs/2601.19747)  
**OpenReview**: [https://openreview.net/forum?id=b570WrnLlN](https://openreview.net/forum?id=b570WrnLlN)  
**Code**: [https://github.com/Veri-Sure/Veri-Sure](https://github.com/Veri-Sure/Veri-Sure)  
**Area**: Code Intelligence  
**Keywords**: RTL Code Generation, Multi-Agent System, Temporal Waveform Tracing, Static Program Slicing, Formal Verification  
**Web**: [https://en.papernotes.org/NeurIPS2026/code_intelligence/veri-sure_multi-agent_rtl_code_generation_with_temporal_tracing_slicing_and_form/](https://en.papernotes.org/NeurIPS2026/code_intelligence/veri-sure_multi-agent_rtl_code_generation_with_temporal_tracing_slicing_and_form/)  

## TL;DR
Addressing sparse simulation feedback, whole-file regression, and cross-turn semantic drift in LLM-based RTL synthesis, Veri-Sure establishes a multi-agent closed loop featuring structured design contracts, waveform temporal tracing, static dependency slicing for localized patching, and dual formal verification, achieving a state-of-the-art 93.30% functional Pass@1 on VerilogEval-v2-EXT.

## Background & Motivation
In Electronic Design Automation (EDA) and modern chip design workflows, Register-Transfer Level (RTL) descriptions written in Hardware Description Languages (such as Verilog and SystemVerilog) form the central artifact connecting architectural specifications to downstream synthesis and physical layout. While Large Language Models (LLMs) have achieved remarkable success in software programming, generating hardware RTL directly from natural language specifications remains fundamentally challenging. Unlike software programs governed by sequential execution, hardware descriptions model massively concurrent physical circuits operating under rigid clock timing, multi-cycle latency constraints, and explicit handshake protocols. Due to the relative scarcity of open-source, high-quality HDL corpora, general-purpose LLMs frequently produce code that appears syntactically plausible but violates cycle-accurate timing or protocol semantics.

Existing tool-augmented and agentic RTL generation systems suffer from three pervasive bottlenecks. First, simulation-centric evaluation provides only coarse pass/fail outcomes or sparse error logs, leaving rare temporal corner cases unexercised. Second, debugging routines typically resort to whole-file regeneration, which frequently destroys previously correct sub-circuits, introducing catastrophic regressions and repair hallucinations. Third, across multi-turn repair attempts and agent handoffs, cycle-accurate specification intent is easily reinterpreted or lost, resulting in severe semantic drift.

To overcome these limitations, Veri-Sure abandons unconstrained natural-language multi-turn chat in favor of a tightly coupled, contract-driven verification and debugging loop. **Core idea: Anchor specification intent across agents using a structured design contract, perform precise localized code repair via waveform temporal tracing and static dependency slicing, and inject dual-branch formal verification diagnostics into a regression-free multi-agent loop.**

## Method

### Overall Architecture
Veri-Sure structures the RTL generation and debugging workflow as a cooperative multi-agent system comprising six specialized roles: Architect, Verifier, Coder, Debugger, Asserter, and Boolean Proofer. Rather than interacting via unstructured natural-language dialogues, agents exchange typed intermediate artifacts governed by strict schemas.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Natural Language Specification"] --> B["Design Contract Formulation & Linting<br/>Architect extracts JSON contract & runs Linter"]
    B --> C["Parallel Code & Testbench Synthesis<br/>Coder generates RTL / Verifier generates self-checking TB"]
    C --> D["Verilator Compilation & Simulation"]
    D -->|All checks pass| E["Accepted Verified RTL"]
    D -->|Simulation or compile failure| F["Temporal Tracing & Static Slicing<br/>First-mismatch window + BFS dependency slicing"]
    F --> G["Formal Diagnostic Injection<br/>Asserter temporal assertions + Boolean Proofer SMT miter"]
    G --> H["Localized Patching & Rollback Guard<br/>Debugger patches suspect blocks & checks failure signature"]
    H -->|Iterative re-test| D
```

The process begins when the Architect parses the natural language prompt into a machine-readable JSON design contract capturing port interfaces, clock/reset semantics, per-output latency, and functional rules, validated by a contract linter. The Verifier synthesizes a self-checking testbench while the Coder produces synthesizable RTL. Verilator compiles and runs the simulation. Upon failure, the framework extracts Value Change Dump (VCD) waveforms to locate the earliest divergence cycle, invokes AST-based static dependency slicing to pinpoint suspect blocks, and queries the Asserter and Boolean Proofer for formal diagnostic hints. The Debugger then modifies only the suspect blocks; any patch that fails to strictly improve the failure signature is immediately rolled back, iterating until all checks pass or the repair budget is exhausted.

### Key Designs

**1. Structured Design Contract and Schema Linting: Eliminating Cross-Agent Semantic Drift**
Natural-language specifications frequently under-specify critical hardware parameters such as reset polarity (active-high vs. active-low), clock edge sensitivity, or cycle latency, leading to conflicting assumptions across agents. The Architect translates the prompt into an authoritative JSON contract recording `io` lists, `clocking` parameters (sequential flag, active edge, sync/async reset), `timing` annotations (cycle latency per output signal), and `functional_summary` behavioral rules. A dedicated linter verifies schema validity, signal naming integrity, and clock closure before any code is generated. If errors are identified, the Architect is re-prompted for up to two rounds, ensuring ambiguous assumptions are resolved prior to synthesis.

**2. Waveform-Driven Temporal Tracing and Static Slicing: Enabling Localized Patching and Rollback Guard**
Whole-file regeneration during debugging creates high variance and risks regressions in unrelated circuit logic. Veri-Sure analyzes the simulation VCD trace to determine the exact earliest failure timestamp $t_f = \min\{t \mid \mathbf{O}_{\mathrm{DUT}}(t) \neq \mathbf{O}_{\mathrm{exp}}(t)\}$ and extracts a 10-edge window prior to $t_f$. A lightweight alignment check evaluates sample shifts $\delta \in \{-1, 0, +1\}$ to immediately diagnose off-by-one latency or wrong-edge updates. In parallel, a static dependency slicer powered by `tree-sitter-verilog` extracts write sets $W(B)$ and read sets $R(B)$ across procedural blocks and continuous assignments, constructing a global signal driver map:
$$\mathcal{D}(s) = \{B \mid s \in W(B)\}, \quad B_j \leftarrow B_i \iff W(B_i) \cap R(B_j) \neq \emptyset$$
Performing a bounded backward BFS (depth limit $d_{\max}=2$) from failing output signals yields a compact suspect block set $\mathcal{B}_{\mathrm{sus}}$. The Debugger is strictly restricted to editing blocks within $\mathcal{B}_{\mathrm{sus}}$. Each candidate patch is evaluated via its failure signature $\sigma(\text{RTL}) = (t_f, m)$; patches are retained only if $t_f$ is delayed or total mismatches $m$ decrease at the same $t_f$, rolling back regressive edits immediately.

**3. Dual-Branch Formal Verification for Diagnostic Guidance: Decoupling Timing and Combinational Faults**
Finite simulation stimuli often fail to trigger subtle corner cases in deep sequential logic or complex datapaths. Veri-Sure integrates two formal verification branches to supply actionable hints. The Asserter generates non-intrusive SystemVerilog assertions derived from clocking and latency rules, binding them to the DUT under Verilator to trap protocol violations and misaligned resets. Simultaneously, for outputs annotated with zero cycle latency and proven to lack internal clocked state ($\mathcal{Y}_{\mathrm{comb}}$), the Boolean Proofer synthesizes a reference specification model from the contract and builds a combinational miter:
$$e(\mathbf{x}) = \bigvee_{y \in \mathcal{Y}_{\mathrm{comb}}} \Big(y_{\mathrm{DUT}}(\mathbf{x}) \neq y_{\mathrm{spec}}(\mathbf{x})\Big)$$
SymbiYosys and the Z3 SMT solver prove $\forall \mathbf{x}, e(\mathbf{x}) = 0$. If inequivalence is detected, the counterexample assignment $\mathbf{x}^\star$ is parsed into concrete stimulus vectors and injected into the Debugger prompt. Because formal artifacts stem from LLM-derived contracts, they serve strictly as diagnostic hints, while the executable golden testbench remains the ultimate acceptance gate.

### A Worked Example
Consider an 8-bit signed multiplier (Prob157) using two's-complement arithmetic that initially failed simulation. Static dependency analysis verified that all outputs were combinational ($\text{latency}=0$). The Boolean Proofer formulated a miter against the reference contract model, and SymbiYosys quickly returned a counterexample: when multiplier operand $b$ had its most significant bit asserted ($b[7]=1$), the arithmetic result diverged drastically. The formal diagnostic pinpointed that the generated implementation treated $b$ as unsigned, omitting the negative weight contribution $-b[7] \cdot 2^7$ during partial-product accumulation. Injected with this exact witness and guided by the sliced partial-product adder blocks, the Debugger applied a minimal 5-line sign-extension patch, passing full functional verification on the subsequent iteration.

## Key Experimental Results

### Main Results
The authors evaluated Veri-Sure on VerilogEval-v2-EXT, an extended benchmark comprising 209 problems (including 53 newly contributed industrial-grade tasks covering UART/SPI protocols, FIFOs, complex state machines, and DSP datapaths) stratified into Easy, Medium, and Hard tiers. Evaluations benchmarked syntax pass rates and functional Pass@1 against 15 standalone LLMs, iterative single-agent simulator feedback loops, and leading multi-agent frameworks.

| Method / System | Backbone Model | Easy Func. (%) | Medium Func. (%) | Hard Func. (%) | Overall Func. Pass@1 (%) |
|---|---|---|---|---|---|
| GPT-5.2 (Standalone) | - | 94.12 | 79.12 | 59.70 | 76.56 |
| Gemini-3-Pro (Standalone) | - | 94.12 | 85.71 | 62.69 | 80.38 |
| DeepSeek-3.2 (Standalone) | 685B (37B) | 80.39 | 64.84 | 41.79 | 61.24 |
| Single-Agent Feedback (w. GPT-5.2) | GPT-5.2 | 96.08 | 81.32 | 59.70 | 77.99 |
| VerilogCoder (w. GPT-5.2) | GPT-5.2 | 94.12 | 90.11 | 68.66 | 84.21 |
| MAGE (w. GPT-5.2) | GPT-5.2 | 96.08 | 95.60 | 77.61 | 89.95 |
| **Veri-Sure (w. DS-3.2)** | DeepSeek-3.2 | 90.20 | 73.63 | 53.73 | **71.29** |
| **Veri-Sure (w. GPT-5.2)** | GPT-5.2 | **100.00** | **95.60** | **85.07** | **93.30** |

### Ablation Study
The ablation analysis isolates the performance contribution of each architectural component using GPT-5.2 as the backbone model.

| Configuration | Hard Func. Pass@1 (%) | Overall Func. Pass@1 (%) | Note |
|---|---|---|---|
| Full Veri-Sure | 85.07 | 93.30 | full model |
| w/o Design Contract | 82.09 (↓2.98) | 90.43 (↓2.87) | removes structured contract & linter |
| w/o Tracing only | 76.12 (↓8.95) | 88.04 (↓5.26) | removes VCD waveform timing analysis |
| w/o Slicing only | 77.61 (↓7.46) | 89.00 (↓4.30) | removes AST backward dependency slicing |
| w/o Patching only | 79.10 (↓5.97) | 89.95 (↓3.35) | uses full-file regeneration instead of patches |
| w/o Tracing, Slicing & Patching | 68.66 (↓16.41) | 82.30 (↓11.00) | disables trace, slice, and patch loop |
| w/o Formal Verification | 73.13 (↓11.94) | 89.47 (↓3.83) | removes Asserter & Boolean Proofer |

### Key Findings
- **Localized edits dramatically minimize modification entropy**: Localized patching edits an average of only 7.9 lines (292 characters) per repair, compared to 68.8 lines (1,944 characters) in whole-file rewrites. Reverting to full-file regeneration drops overall Pass@1 by 3.35% due to destabilizing regressions.
- **Formal verification is vital for high-complexity circuits**: On the Hard subset, removing the formal verification branch induces a sharp 11.94% drop, confirming that SMT counterexamples expose corner-case bugs that finite testbench vectors fail to uncover.
- **Superior token and cost efficiency**: Despite incorporating rich diagnostic prompts, Veri-Sure averages only 3,653 output tokens and \$0.160 per task (\$0.131 with caching), achieving lower costs than MAGE (\$0.806) and VerilogCoder (\$0.209) because compact patch generation avoids expensive full-file regeneration.

## Highlights & Insights
- **Waveform-Level Timing Shift Diagnosis**: By evaluating multi-edge correlation shifts ($\delta \in \{-1, 0, +1\}$), the system transforms opaque simulator mismatches into actionable timing alignment hints (e.g., detecting one-cycle latency lag or inverted sampling edges).
- **Monotonic Debugging with Rollback Protection**: Pairing static dependency slicing with failure signature evaluation ensures that non-improving patches are instantly reverted, establishing a monotonic convergence trajectory.
- **Cross-Domain Architectural Transferability**: Porting classical software concepts (design-by-contract and program slicing) into hardware EDA yields an effective blueprint for high-level synthesis (HLS) and hardware-software co-verification agent design.

## Limitations & Future Work
- **Long-Horizon Protocol FSMs and Floating-Point Math**: Among the 13 true failures, 76.9% stem from complex sequential state transitions and 23.1% involve subtle numerical arithmetic (e.g., IEEE floating-point normalization and rounding). Natural-language ambiguity in these domains can misdirect initial contract synthesis.
- **SMT Solver Scalability and Timeouts**: SMT solvers struggle with nonlinear arithmetic operators, resulting in occasional timeouts or UNKNOWN verdicts that yield no usable counterexamples.
- **Future Directions**: Integrating formal property specification languages (SVA/PSL) directly at the architecture stage and developing domain-specific heuristic provers to scale symbolic verification across deeper sequential pipelines.

## Related Work & Insights
- **vs MAGE / VerilogCoder**: Prior multi-agent HDL generators rely on unconstrained chat and textual simulation feedback, leading to semantic drift and regression-heavy rewrites. Veri-Sure establishes immutable design contracts and waveform-grounded static slicing for localized patching.
- **vs RTL-Repair / CirFix**: Traditional automated hardware repair depends on rigid genetic mutations or template synthesis. Veri-Sure unites the generative flexibility of frontier LLMs with the mathematical rigor of formal counterexample witnesses.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant integration of design contracts, static dependency slicing, and dual formal verification tailored to RTL semantics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated across 15 models with 53 newly contributed industrial tasks, stratified difficulties, and rigorous cost analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Highly coherent, mathematically rigorous, and precisely contextualized within EDA workflows.
- Value: ⭐⭐⭐⭐⭐ Sets a compelling standard for reliable, regression-free LLM-assisted digital hardware design.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] VeriMaAS: Automated Multi-Agent Workflows for RTL Design](../../NeurIPS2025/code_intelligence/automated_multi-agent_workflows_for_rtl_design.md)
- [\[NeurIPS 2026\] FORALL-LEAN-AGENT for Auditable Reasoning in Formal Mathematics and Software Verification](https://en.papernotes.org/NeurIPS2026/code_intelligence/forall_lean_agent_for_auditable_reasoning_in_formal_mathematics_and_so/)
- [\[NeurIPS 2026\] LibEvoBench: Probing Temporal Knowledge Stratification in Code Generation Models](https://en.papernotes.org/NeurIPS2026/code_intelligence/libevobench_probing_temporal_knowledge_stratification_in_code_generation_models/)
- [\[ICLR 2026\] SpotIt: Evaluating Text-to-SQL Evaluation with Formal Verification](../../ICLR2026/code_intelligence/spotit_evaluating_text-to-sql_evaluation_with_formal_verification.md)
- [\[ICLR 2026\] Local Success Does Not Compose: Benchmarking Large Language Models for Compositional Formal Verification](../../ICLR2026/code_intelligence/local_success_does_not_compose_benchmarking_large_language_models_for_compositio.md)

</div>

<!-- RELATED:END -->

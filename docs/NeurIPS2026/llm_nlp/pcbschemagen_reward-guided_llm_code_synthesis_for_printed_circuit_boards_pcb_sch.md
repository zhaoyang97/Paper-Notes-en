---
title: >-
  [Paper Note] PCBSchemaGen: Reward-Guided LLM Code Synthesis for Printed Circuit Boards (PCB) Schematic Design with Structured Verification
description: >-
  [NeurIPS 2026][LLM (Other)][PCB schematic generation] Addressing the absence of unit tests and golden references in PCB schematic design, PCBSchemaGen introduces a training-free inference-time framework that pairs a datasheet-induced knowledge graph with a deterministic 5-layer continuous-reward verifier and a Thompson Sampling arm-acquiring bandit, boosting the Pass@1 of an open-weight 31B model to 81.3% and zero-shot transferring across held-out commercial circuits.
tags:
  - "NeurIPS 2026"
  - "LLM (Other)"
  - "PCB schematic generation"
  - "code synthesis"
  - "process reward model"
  - "knowledge graph"
  - "Thompson Sampling"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/pcbschemagen_reward-guided_llm_code_synthesis_for_printed_circuit_boards_pcb_sch/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/pcbschemagen_reward-guided_llm_code_synthesis_for_printed_circuit_boards_pcb_sch/) for clean math rendering, diagrams, and cross-venue search.

# PCBSchemaGen: Reward-Guided LLM Code Synthesis for Printed Circuit Boards (PCB) Schematic Design with Structured Verification

**Conference**: NeurIPS 2026  
**arXiv**: [2602.00510](https://arxiv.org/abs/2602.00510)  
**OpenReview**: [https://openreview.net/forum?id=tSDSSdj4mC](https://openreview.net/forum?id=tSDSSdj4mC)  
**Code**: [https://github.com/HZou9/PCBSchemaGen_v2](https://github.com/HZou9/PCBSchemaGen_v2)  
**Area**: LLM (Other)  
**Keywords**: PCB schematic generation, code synthesis, process reward model, knowledge graph, Thompson Sampling  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/pcbschemagen_reward-guided_llm_code_synthesis_for_printed_circuit_boards_pcb_sch/](https://en.papernotes.org/NeurIPS2026/llm_nlp/pcbschemagen_reward-guided_llm_code_synthesis_for_printed_circuit_boards_pcb_sch/)  

## TL;DR
Addressing the absence of unit tests and golden references in PCB schematic design, PCBSchemaGen introduces a training-free inference-time framework that pairs a datasheet-induced knowledge graph with a deterministic 5-layer continuous-reward verifier and a Thompson Sampling arm-acquiring bandit, boosting the Pass@1 of an open-weight 31B model to 81.3% and zero-shot transferring across held-out commercial circuits.

## Background & Motivation
Printed circuit board (PCB) schematic design is the critical engineering bridge between component selection and physical board layout, underpinning electronic hardware across consumer devices, electric vehicles, and modern AI computing infrastructure. Recent advances in large language models (LLMs) have demonstrated impressive code synthesis capabilities in general software programming and digital RTL generation (e.g., Verilog). However, board-level PCB schematic generation remains virtually untouched by generative automation, forcing hardware engineering teams to rely on months of tedious, manual iterative design across real integrated circuit (IC) packages and pin-level constraints.

This domain suffers from three foundational obstacles that break standard code synthesis pipelines. First, **extreme data scarcity**: unlike digital logic with massive open-source code repositories, board-level PCB schematic projects lack public corpora at the scale required for supervised fine-tuning. Second, **the absence of a reference-free reward oracle**: unit tests—the ubiquitous verification mechanism in general code generation—do not exist for PCB schematics, per-task golden netlists are unavailable at inference time, and traditional analog tools like SPICE simulate idealized functional behavior only after an already-correct schematic is given, completely failing to validate real IC pinout selection or pin-level interconnection legality. Third, **heterogeneous real-world physical constraints**: real PCB schematics must interface with commercial off-the-shelf ICs across diverse vendors with strict physical packages and electrical rules, rendering idealized device modeling ineffective.

To overcome the lack of executable unit tests, golden references, and real package constraints, this paper approaches schematic synthesis from an inference-time optimization perspective. Rather than updating model weights, the framework freezes the LLM as a proposal engine, leverages domain physical and electrical invariants as deterministic verifiers, and frames multi-turn candidate repair as an online exploration-exploitation bandit problem. **Core idea: build a training-free inference-time framework that grounds LLM decoding in datasheet-induced schema knowledge graphs to generate KiCad-compatible SKiDL code, evaluates candidates via a deterministic 5-layer continuous-reward verifier with pin-level error localization, and refines designs using an arm-acquiring Thompson Sampling bandit with reward-informed Beta priors.**

## Method

### Overall Architecture
PCBSchemaGen transforms a natural language specification $\mathcal{T} = (d, \mathcal{I}, \mathcal{O}, \mathcal{C})$—comprising functional requirements $d$, input/output nets $\mathcal{I}, \mathcal{O}$, and a required component set $\mathcal{C}$—into executable SKiDL (Python) code $c \in \mathcal{P}$ that compiles into KiCad schematics, netlists, and PCB projects. The system operates as a closed propose $\to$ verify $\to$ refine loop. First, Unified Context Assembly (UCA) retrieves relevant IC schema entries from a domain knowledge graph to ground the frozen LLM's initial SKiDL generation. Next, the generated script executes inside a lightweight tmpfs sandbox to instantiate a bipartite component-net graph, which is verified by a deterministic 5-layer physical/electrical hierarchy. The verifier assigns a continuous reward $\mathcal{V}(c) \in [0, 1]$ and pin-localized diagnostics. Finally, an arm-acquiring multi-armed bandit guided by Thompson Sampling and adaptive generation temperatures selects the best candidate branch and prompts the LLM for iterative refinement until verification passes or the inference budget is exhausted.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Natural Language Hardware Spec & Pin Definitions<br/>𝒯 = (d, ℐ, 𝒪, 𝒞)"] --> B["Schema-Induced Knowledge Graph & Unified Context Assembly<br/>32-role ontology and 4 constraint predicate templates"]
    B --> C["Frozen LLM SKiDL Code Synthesis<br/>Python script instantiating ICs and net connections"]
    C --> D["5-Layer Deterministic Structural Verifier<br/>Hierarchical check over L1-L4 producing reward r ∈ [0, 1]"]
    D -->|Passed r = 1.0| E["KiCad-Ready Schematic Project & Netlist<br/>Downstream ERC/DRC check and PCB fabrication"]
    D -->|Failed r < 1.0| F["Pin-Level Error Localization<br/>Extract highest-priority failing layer error set"]
    F --> G["Thompson Sampling Arm-Acquiring Bandit Refinement<br/>Reward-informed Beta prior + adaptive temperature exploration"]
    G -->|Candidate arm selection & feedback prompt assembly| C
```

### Key Designs

**1. Schema-Induced Knowledge Graph and Unified Context Assembly: grounding commercial IC pinouts and mitigating prompt bloat**  
Off-the-shelf LLMs frequently hallucinate pin names, misassign power pins, or leave critical pins floating when generating netlists for multi-pin commercial ICs. To establish domain grounding, the authors build a three-stage automated pipeline that extracts structured knowledge $\mathcal{K}_{\text{IC}}$ directly from official vendor datasheet PDFs. A layout-aware parser extracts pin tables and application circuit text; an LLM at low temperature classifies physical pins into a closed 32-role ontology spanning 7 functional groups (Power Supply, Signal I/O, Logic, MOSFET, Buck Regulator, Half-Bridge, and Transformer/Passive); and four formal constraint-predicate templates are instantiated—supply pairs ($\sigma(p_{\text{vdd}}) \neq \sigma(p_{\text{gnd}})$), mandatory connections ($\forall p \in P: \sigma(p) \neq \emptyset \wedge |\sigma(P)| = 1$), driving pairs ($|\text{Endpoints}(\sigma(p_{\text{gate}}))| \geq 2$), and differential pair distinction ($\sigma(p_+) \neq \sigma(p_-)$). Each IC yields a concise $\sim 300$-token JSON entry. At inference time, Unified Context Assembly (UCA) performs two-stage catalog retrieval, expanding only the required IC entries into prompt context. This cuts context size in half ($\sim 18\text{k}$ tokens vs. $\sim 35\text{k}$ tokens for the full library) while eliminating distracting irrelevancies.

**2. 5-Layer Deterministic Process Reward Verifier: providing dense continuous feedback and pin-level error attribution**  
To replace missing unit tests and expensive learned reward models, PCBSchemaGen introduces a deterministic Python verifier that maps a generated component-net bipartite graph $G=(V_C \cup V_N, E)$ into a continuous scalar reward $\mathcal{V}(c) \in [0, 1]$. The verifier checks five layers in priority order (lowest base reward corresponds to highest severity): L1 checks basic Electrical Rule Check (ERC) invariants via BFS (detecting VDD-GND shorts, power unreachability, and floating grounds); L4 validates power-electronics physical invariants (Kelvin source independence, gate resistors, isolated ground domains, and bus decoupling caps); L1b evaluates pairwise pin-role compatibility along shared nets; L2 checks subcategory circuit templates (e.g., decoupling capacitor placement); and L3 verifies topology signatures by performing VF2 subgraph isomorphism against reference circuit motifs (e.g., synchronous buck, half-bridge). If $\ell^\star$ is the highest-priority failing layer and $|E_{\ell^\star}|$ is its error count, the continuous reward linearly interpolates upward toward the next layer:

$$\mathcal{V}(c) = r_{\text{base}}^{(\ell^\star)} + \left(r_{\text{base}}^{(\ell^\star+1)} - r_{\text{base}}^{(\ell^\star)}\right) \cdot \left(1 - \min\left(\frac{|E_{\ell^\star}|}{E_{\max}^{(\ell^\star)}}, 1\right)\right) \in [0, 1]$$

This potential function ensures that eliminating higher-priority errors strictly improves reward, while the verifier pinpoints exact pin numbers and failing predicates in natural language feedback.

**3. Thompson Sampling Arm-Acquiring Bandit with Adaptive Temperature: balancing exploration and exploitation in iterative repair**  
In iterative refinement, greedy pursuit often gets trapped in flawed local minima of early code, whereas random retries discard structural progress. The framework models multi-turn refinement as an arm-acquiring multi-armed bandit where each refinement step registers a newly generated candidate arm. To exploit the continuous reward signal, the algorithm generalizes Beta-Bernoulli conjugate updating: each newly registered arm $a$ with parent reward $r_a$ is initialized with a reward-informed Beta prior $\alpha_a^{\text{prior}} = s + C \cdot r_a$ and $\beta_a^{\text{prior}} = s + C \cdot (1 - r_a)$ (with fixed hyper-parameters $s=1, C=5$). Upon observing continuous reward $r_t \in [0, 1]$, fractional posterior updates are performed:

$$\alpha_{a^\star} \leftarrow \alpha_{a^\star} + r_t, \quad \beta_{a^\star} \leftarrow \beta_{a^\star} + (1 - r_t)$$

Action selection samples $\tilde{\theta}_i \sim \text{Beta}(\alpha_i, \beta_i)$ across active arms to select the arm for the next query. Furthermore, an adaptive temperature schedule $\tau_t = \text{clamp}(\tau_{\text{base}} \cdot \gamma(\text{type}_t, r_{a^\star}), 0.1, 1.0)$ regulates sampling diversity: minor syntax bugs trigger low-temperature surgical fixes ($\gamma=0.6$); high-reward topology errors trigger conservative exploitation ($r \geq 0.5 \implies \gamma=0.8$); while low-reward topology failures and extraction errors trigger elevated temperatures ($\gamma=1.4 \sim 1.6$) to explore alternative circuit topologies.

### Loss & Training
PCBSchemaGen is entirely training-free and operates solely at inference time without modifying underlying LLM parameters. The objective is to maximize cumulative expected reward, or equivalently minimize cumulative Bayesian regret, over a finite query budget $T$:

$$\pi^\star = \arg\max_\pi \mathbb{E}_{c_t \sim \pi}\left[\sum_{t=1}^T \mathcal{V}(c_t)\right], \quad \mathcal{R}_T(\pi) = \mathbb{E}\left[\sum_{t=1}^T \bigl(\mathcal{V}^\star - \mathcal{V}(c_t)\bigr)\right]$$

The theoretical Bayesian regret scales as $\mathbb{E}[\mathcal{R}_T] = \tilde{\mathcal{O}}(\sqrt{K_T T})$. In all primary evaluations, the per-trajectory budget is fixed at $T=4$ (1 initial proposal + up to 3 refinement rounds), evaluated over $n=15$ independent trials per task. Code runs in an isolated tmpfs sandbox with a 60-second execution timeout, 4 GB RAM ceiling, and no network access.

## Key Experimental Results

### Main Results
Evaluation spans two newly constructed benchmarks: **PCBBench** (62 expert-authored tasks across 22 unified circuit domains and 41 commercial ICs, split into 17 Easy, 28 Medium, and 17 Hard) and **Open-Schematics-Eval** (OSE; 165 tasks derived from open-source hardware schematics featuring 439 commercial ICs, split into 40 Easy, 48 Medium, and 77 Hard, evaluated with completely frozen verifier code and prompts as a held-out test). Across 11 LLMs, the baseline is Circuitron on Gemma-4-31B.

The table below reports Pass@1 / Pass@5 (in %) under budget $T=4$ with $n=15$ trials per task:

| Benchmark / Tier | Circuitron (Gemma-4) | InternLM3-8B | DeepSeek-V3.2 | Gemma-4-31B (Ours) | Gemini-3.1 Pro | GPT-5.4 |
|---|---|---|---|---|---|---|
| **PCBBench (62 tasks)** | | | | | | |
| Easy (17) | 53.3 / 99.3 | 27.1 / 66.0 | 97.6 / 100.0 | **98.0** / 100.0 | 96.9 / 100.0 | 95.3 / 98.4 |
| Medium (28) | 54.2 / 99.3 | 11.7 / 32.6 | 88.8 / 98.4 | 91.9 / 97.6 | 98.8 / 100.0 | **98.6** / 100.0 |
| Hard (17) | 10.2 / 57.1 | 0.0 / 0.0 | 53.7 / 90.1 | 47.1 / 80.0 | 84.3 / 97.5 | **85.1** / 99.0 |
| **Overall (All)** | 41.9 / 95.8 | 12.7 / 32.8 | 81.6 / 96.6 | 81.3 / 93.4 | **94.3** / 99.3 | 94.0 / 99.3 |
| **Open-Schematics-Eval (165 tasks)** | | | | | | |
| Easy (40) | 48.2 / 98.1 | 8.3 / 23.0 | 76.2 / 94.2 | 86.8 / 94.5 | — | **87.8** / 96.3 |
| Medium (48) | 26.0 / 84.6 | 0.8 / 4.0 | 43.5 / 70.4 | 66.1 / 82.7 | — | **86.0** / 97.7 |
| Hard (77) | 3.2 / 8.3 | 0.1 / 0.4 | 30.3 / 58.9 | 63.4 / 83.9 | — | **70.7** / 86.0 |
| **Overall (All)** | 20.7 / 48.4 | 2.3 / 6.9 | 45.3 / 70.8 | 69.8 / 86.1 | — | **79.3** / 91.9 |

### Ablation Study
Ablations on Gemma-4-31B isolate the individual contributions of bandit search strategies, reward structures, knowledge graph levels, and feedback granularity.

| Axis / Configuration | Easy Pass@1 | Medium Pass@1 | Hard Pass@1 | Overall Pass@1 | Gap ($\Delta$) |
|---|---|---|---|---|---|
| **Refinement Strategy (PCBBench)** | | | | | |
| S0: Pass@4 i.i.d. sampling (no refinement) | 91.0 | 74.8 | 6.7 | 60.54 | -20.75 |
| S1: $\epsilon$-greedy ($\epsilon=0.2$) | 94.9 | 84.0 | 41.2 | 75.27 | -6.02 |
| S2: Binary Thompson Sampling (REx-style) | 97.6 | 84.8 | 40.4 | 76.13 | -5.16 |
| S3: UCB1 policy | 98.4 | 87.4 | 40.4 | 77.50 | -3.79 |
| S4: Greedy (best-mean arm) | 96.9 | 87.4 | 45.1 | 78.40 | -2.89 |
| **PCBSchemaGen (TS-fractional, ours)** | **98.0** | **91.9** | **47.1** | **81.29** | **Ref.** |
| **Component Ablation (PCBBench)** | | | | | |
| Reward: Binary $\{0, 1\}$ | 97.3 | 86.7 | 39.0 | 72.7 | -5.3 |
| Reward: Continuous $[0, 1]$ (ours) | 100.0 | 90.0 | 48.6 | 78.0 | Ref. |
| Knowledge Graph: None | 43.5 | 31.7 | 2.0 | 26.8 | -54.5 |
| Knowledge Graph: Component-only | 95.3 | 92.1 | 36.1 | 77.6 | -3.7 |
| Knowledge Graph: Schema-induced (ours) | 98.0 | 91.9 | 47.1 | 81.3 | Ref. |
| Feedback Granularity: None (binary) | 83.9 | 69.8 | 11.8 | 57.7 | -23.6 |
| Feedback Granularity: Weak (category-level) | 85.5 | 73.8 | 13.3 | 60.4 | -20.9 |
| Feedback Granularity: Pin-level (ours) | 98.0 | 91.9 | 47.1 | 81.3 | Ref. |

### Key Findings
- **The refinement loop is the primary performance driver; bandit policy provides secondary gains**: Introducing the verifier feedback loop lifts Overall Pass@1 by +20.75 pp over the no-refinement baseline ($60.54\% \to 81.29\%$). Within the loop, Thompson Sampling with fractional updates outperforms greedy selection by +2.89 pp Overall and +2.0 pp on Hard tasks, preventing premature convergence to flawed topologies.
- **Schema-induced KG and pin-level localization are indispensable for complex designs**: Stripping the knowledge graph causes Hard Pass@1 to collapse from $47.1\%$ to $2.0\%$ (a 54.5 pp drop overall). Similarly, replacing pin-level diagnostics with coarse category-level feedback drops Hard pass rates to $13.3\%$, confirming that localized attribution is essential for multi-pin IC repair.
- **High verifier fidelity and robust out-of-distribution transfer**: In a blind evaluation of 300 generated designs by an independent senior PCB engineer, the 5-layer verifier achieved Cohen's $\kappa = 0.91$ ($95.2\%$ F1). On the held-out Open-Schematics-Eval suite featuring 439 previously unseen ICs, the framework achieved $79.3\%$ Overall Pass@1 with GPT-5.4 with zero verifier modifications.

## Highlights & Insights
- **Formulating reference-free code synthesis via deterministic continuous process rewards**: In domains where executable unit tests are impossible, the paper elegantly derives a dense, layered process reward model directly from vendor physical rules, overcoming the sample inefficiency and opacity of neural PRMs.
- **Physical fabrication and hardware bring-up validation**: Beyond software compilation, the authors deployed the pipeline to design a 5000 W AC-DC industrial power converter. The generated SKiDL script was exported to KiCad, laid out on a 4-layer board passing DRC, fabricated, reflow-soldered, and powered up successfully on the first attempt.
- **Generalizable arm-acquiring bandit paradigm for constrained synthesis**: Coupling parent-reward Beta priors with error-aware adaptive generation temperatures provides a reusable blueprint for other highly constrained engineering synthesis domains (such as CAD modeling and ASIC layout planning).

## Limitations & Future Work
- **Lack of dynamic SPICE functional simulation and high-speed physical modeling**: The 5-layer verifier guarantees structural and electrical rule correctness, but does not simulate analog transient waveforms, electromagnetic compatibility (EMC/EMI), or board-level thermal dissipation.
- **Model capacity floor**: For models below $\sim 8\text{B}$ parameters (e.g., InternLM3-8B), refinement gains drop to single digits on Hard tasks, demonstrating that the inference-time framework requires a baseline level of reasoning and code syntax capability.
- **Ontology coverage for RF and ultra-high-speed designs**: The 32-role ontology and 4 predicate templates are currently tailored to power electronics, microcontrollers, and mixed-signal boards; extending to high-speed SerDes, RF microwave circuits, or multi-die SoCs will require additional pin roles and high-frequency design invariants.

## Related Work & Insights
- **vs Circuitron**: Circuitron relies on static prompt-based two-stage planning without closed-loop verification. Under the same Gemma-4-31B backbone, PCBSchemaGen improves Overall Pass@1 from $41.9\%$ to $81.3\%$ on PCBBench, and rescues Hard task performance from $10.2\%$ to $47.1\%$.
- **vs AnalogCoder / AutoCircuit-RL**: Prior circuit generation works focus on idealized MOSFET-level analog sub-circuits validated via SPICE netlists. PCBSchemaGen bridges the gap to board-level PCB schematics involving real commercial ICs with multi-pin packaging constraints.
- **vs REx / UnitCoder**: Standard iterative refinement frameworks rely on binary unit-test signals with uninformative uniform priors. PCBSchemaGen leverages continuous structural rewards to seed reward-informed Beta priors, substantially improving exploration efficiency under constrained compute budgets.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering framework combining datasheet schema induction, deterministic continuous process verification, and arm-acquiring Thompson Sampling for reference-free PCB schematic generation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 11 LLMs and 227 real-world IC tasks, backed by rigorous ablations, blind expert validation ($\kappa=0.91$), and physical 5000 W hardware prototyping.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear, technically rigorous, and well-structured presentation of complex engineering and algorithmic concepts.
- Value: ⭐⭐⭐⭐⭐ Sets a foundational benchmark and reference architecture for applying LLMs to electronic design automation without unit tests.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] ReLoop: Structured Modeling and Behavioral Verification for Reliable LLM-Based Optimization](reloop_structured_modeling_and_behavioral_verification_for_reliable_llm-based_op.md)
- [\[NeurIPS 2026\] MemReward: Graph-Based Experience Memory for LLM Reward Prediction with Limited Labels](https://en.papernotes.org/NeurIPS2026/llm_nlp/memreward_graph_based_experience_memory_for_llm_reward_prediction_with_limi/)
- [\[ICLR 2026\] Rethinking Code Similarity for Automated Algorithm Design with LLMs](../../ICLR2026/llm_nlp/rethinking_code_similarity_for_automated_algorithm_design_with_llms.md)
- [\[NeurIPS 2026\] Rethinking Structured Generation: Can Graph-Based Reasoning Resolve Ambiguity?](https://en.papernotes.org/NeurIPS2026/llm_nlp/rethinking_structured_generation_can_graph-based_reasoning_resolve_ambiguity/)
- [\[NeurIPS 2026\] Dependency-Guided Parallel Decoding in Discrete Diffusion Language Models](dependency_guided_parallel_decoding_in_discrete_diffusion_language_models.md)

</div>

<!-- RELATED:END -->

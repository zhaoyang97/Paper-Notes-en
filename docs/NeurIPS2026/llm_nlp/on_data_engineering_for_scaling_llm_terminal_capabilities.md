---
content_hash: 2f5692a6e66283dc
description: '[NeurIPS 2026][LLM (Other)][terminal agent] Addressing the scarcity
  and proprietary nature of terminal agent training data, this paper introduces Terminal-Task-Gen,
  a synthetic data pipeline yielding the Terminal-Corpus dataset, and develops Nemotron-Terminal
  models that outperform 480B-scale frontier baselines on Terminal-Bench 2.0 with
  only 32B parameters.'
tags:
- NeurIPS 2026
- LLM (Other)
- terminal agent
- data engineering
- synthetic task generation
- trajectory collection
- supervised fine-tuning
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/on_data_engineering_for_scaling_llm_terminal_capabilities/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/on_data_engineering_for_scaling_llm_terminal_capabilities/) for clean math rendering, diagrams, and cross-venue search.

# On Data Engineering for Scaling LLM Terminal Capabilities

**Conference**: NeurIPS 2026  
**arXiv**: [2602.21193](https://arxiv.org/abs/2602.21193)  
**Code**: [https://huggingface.co/collections/nvidia/nemotron-terminal](https://huggingface.co/collections/nvidia/nemotron-terminal)  
**Area**: LLM (Other)  
**Keywords**: terminal agent, data engineering, synthetic task generation, trajectory collection, supervised fine-tuning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/on_data_engineering_for_scaling_llm_terminal_capabilities/](https://en.papernotes.org/NeurIPS2026/llm_nlp/on_data_engineering_for_scaling_llm_terminal_capabilities/)  

## TL;DR
Addressing the scarcity and proprietary nature of terminal agent training data, this paper introduces Terminal-Task-Gen, a synthetic data pipeline yielding the Terminal-Corpus dataset, and develops Nemotron-Terminal models that outperform 480B-scale frontier baselines on Terminal-Bench 2.0 with only 32B parameters.

## Background & Motivation
As large language models increasingly transition into real-world software engineering scenarios, proficient interaction within command-line interfaces (CLI) has emerged as a fundamental capability for autonomous agents. Moving beyond isolated code completion to end-to-end task execution, terminal agents must reliably master environment dependency management, multi-stage compilation, runtime troubleshooting, and active debugging. While proprietary systems such as Claude Code and Codex CLI exhibit impressive performance on emerging evaluations like Terminal-Bench, the core data recipes and training methodologies powering state-of-the-art terminal agents remain largely undisclosed.

Currently, terminal agent data synthesis is hindered by two significant bottlenecks: foundational resources are scarce, as acquiring diverse task descriptions paired with valid environment files and dependencies is difficult to scale; and trajectory collection incurs severe engineering complexity. Direct capture of human interactions yields sparse and costly data, whereas generating synthetic trajectories via multi-agent orchestration entails substantial container setup overhead and high failure rates when re-instantiating unique Docker environments for every single problem. Consequently, open-source efforts often rely on simple dataset adapters that wrap standard coding problems, falling short of teaching models how to conduct authentic, long-horizon terminal interactions.

To resolve these limitations, this paper proposes a coarse-to-fine data engineering strategy combining benchmark dataset adaptation with targeted synthetic task generation. **The core idea is to decouple foundational reasoning from terminal-specific operational skills, using rule-based dataset adapters for broad coverage, targeted seed- and skill-based task synthesis to fill critical capability gaps, and pre-built domain Docker containers combined with single-stage data mixing to eliminate environment build bottlenecks.**

## Method

### Overall Architecture
The Terminal-Task-Gen framework operates through a multi-stage, coarse-to-fine pipeline comprising Dataset Adaptation, Synthetic Task Generation, Trajectory Generation, and Post-Processing. First, existing high-quality datasets spanning mathematics, coding, and software engineering are mapped into Terminal-Bench format via lightweight, rule-based templates without requiring an LLM in the loop. Next, task diversity and terminal-specific rigor are expanded via two complementary tracks: Seed-based generation and Skill-based compositional generation across 9 distinct technical domains. Finally, a strong teacher model (DeepSeek-V3.2) interacts with tmux sessions inside pre-built domain Docker containers to generate long-horizon execution trajectories, which are decontaminated and filtered to produce the final SFT corpus.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Multi-Source Data<br/>Public datasets / seed problems / skill taxonomy"] --> B["Dataset Adaptation<br/>Rule-based mapping into terminal instruction & environment"]
    A --> C["Synthetic Task Generation<br/>Seed augmentation & multi-skill composition"]
    B --> D["Pre-built Domain Docker Environments<br/>9 fixed base images eliminating per-task build overhead"]
    C --> D
    D --> E["Trajectory Generation & Execution<br/>Teacher model rollouts in tmux sessions"]
    E --> F["Data Filtering & Decontamination<br/>14-gram deduplication and retaining error recovery traces"]
    F --> G["Nemotron-Terminal Training<br/>Single-stage mixed SFT on Qwen3 (8B / 14B / 32B)"]
```

### Key Designs

**1. Dataset Adaptation: Zero-LLM Benchmark Environment Transformation**
Prior multi-turn agent data synthesis pipelines rely heavily on LLMs to translate raw problems into agent tasks, incurring massive inference costs for large-scale corpora. To overcome this inefficiency, this paper introduces a direct, deterministic adaptation process that converts existing mathematical reasoning (OpenMathReasoning), code reasoning (OpenCodeReasoning), and software engineering benchmarks (SWE-bench series) into Terminal-Bench compliant tasks without an LLM in the loop. For software engineering prompts, the adapter automatically instantiates the buggy repository files at the designated sandbox paths and appends domain-specific execution instruction suffixes (guiding models on command-line editing and local test execution), yielding over 220,000 foundational instances at negligible compute cost.

**2. Synthetic Task Generation: Dual Seed Augmentation and Primitive Skill Composition**
Because adapted datasets reflect the single-turn or function-level constraints of their original sources, they lack authentic system administration, multi-step debugging, and cross-tool orchestration challenges. The framework addresses this by implementing a dual-track synthetic task generator. The seed-based branch takes complex scientific and algorithmic problems, prompting an LLM to add concrete file I/O constraints, boundary edge cases, and automated pytest validation suites without leaking oracle solutions. The skill-based branch leverages a curated taxonomy spanning 9 functional domains (data processing, querying, data science, debugging, dependency management, file operations, scientific computing, security, and system administration), randomly selecting and composing 3 to 5 primitive skills into novel, multi-faceted tasks that demand integrated terminal reasoning.

**3. Pre-Built Domain Docker Environments: Decoupling Task Generation from Environment Validation**
Previous generation workflows typically prompt LLMs to synthesize unique Dockerfiles per task, which frequently causes package installation conflicts, network timeouts, and broken dependency trees that require expensive multi-turn environment repair loops. Instead of generating bespoke containers, this work establishes 9 pre-built, domain-specific Docker images equipped with standard domain toolkits (e.g., pandas and scikit-learn for data science; cryptography and networking utilities for security). Tasks instantiate within these stable base images and retain full flexibility for the agent to install additional runtime packages. This architectural decoupling entirely eliminates per-task container validation overhead, contracts thousands of ephemeral images into 9 shared bases, and enables robust single-pass task generation at massive scale.

**4. Trajectory Retention and Quality Filtering: Preserving Error and Recovery Dynamics**
Standard post-processing pipelines conventionally discard incomplete trajectories or trajectories that fail unit tests (Success-only filtering). However, empirical analysis shows that strict success filtering discards more than half of the synthetic data and inadvertently strips away crucial signals regarding state recovery and error handling. The authors enforce strict 14-gram decontamination against Terminal-Bench 2.0 evaluation sets and eliminate Chinese characters and model identity leaks, but intentionally retain non-success and incomplete execution trajectories. These imperfect trajectories expose the student model to authentic command syntax errors, stack traces, and exploratory diagnostic commands, instilling robust self-correction capabilities in the fine-tuned agent.

### Loss & Training
The models are trained using standard causal language modeling cross-entropy loss, supervised exclusively on the agent's action outputs (the JSON payloads containing analysis, planning, and keystrokes) while masking out environment-emitted terminal state tokens:

$$\mathcal{L}_{\text{SFT}}(\theta) = -\sum_{t \in \mathcal{T}_{\text{action}}} \log P_\theta(y_t \mid y_{<t}, x_{\le t})$$

where $x_{\le t}$ denotes the historical context and environment observation at step $t$, and $y_t$ represents the action tokens generated by the agent. Training utilizes the AdamW optimizer ($\beta_1=0.9, \beta_2=0.95$) with a peak learning rate of $2\times 10^{-5}$, weight decay of $1\times 10^{-4}$, a cosine learning rate scheduler with 10% linear warmup, and gradient clipping at 1.0. Models are trained for 2 epochs with a global batch size of 128 (micro-batch size of 1 per GPU) and a sequence length of 32,768 tokens using the open-source veRL framework with sequence parallelism and CPU offloading. Rather than adopting multi-stage warmups, all data partitions are blended in a single-stage mixed training regime.

## Key Experimental Results

### Main Results
Evaluated on Terminal-Bench 2.0 using the model-agnostic Terminus 2 reference agent, the Nemotron-Terminal models achieve remarkable improvements over their Qwen3 base models and outperform much larger open- and closed-source systems.

| Model | Size | Status | TB 2.0 Accuracy (%) | Gain vs Base |
|---|---|---|---|---|
| Qwen3-8B (Base) | 8B | Open | $2.47 \pm 0.5$ | - |
| Nemotron-Terminal-8B | 8B | Open | $\mathbf{13.0 \pm 2.2}$ | +10.53% |
| Qwen3-14B (Base) | 14B | Open | $4.04 \pm 1.3$ | - |
| Nemotron-Terminal-14B | 14B | Open | $\mathbf{20.2 \pm 2.7}$ | +16.16% |
| Qwen3-32B (Base) | 32B | Open | $3.37 \pm 1.6$ | - |
| Nemotron-Terminal-32B | 32B | Open | $\mathbf{27.4 \pm 2.4}$ | +24.03% |
| GPT-OSS (high) | 20B | Open | $3.10 \pm 1.5$ | - |
| GPT-OSS (high) | 120B | Open | $18.7 \pm 2.7$ | - |
| Qwen3-Coder | 480B | Open | $23.9 \pm 2.8$ | - |
| Gemini 2.5 Flash | - | Closed | $16.9 \pm 2.4$ | - |
| Grok 4 | - | Closed | $23.1 \pm 2.9$ | - |
| GPT-5-Mini | - | Closed | $24.0 \pm 2.5$ | - |
| DeepSeek-V3.2 (Teacher) | 685B | Open Weights | $38.2 \pm 2.9$ | - |

### Ablation Study
Ablations on data components, filtering strategies, and curriculum schedules conducted on Qwen3-8B illustrate the contribution of each design element.

| Configuration / Strategy | # Samples | TB 2.0 Accuracy (%) | Note |
|---|---|---|---|
| **Full Mixture (Nemotron-Terminal-8B)** | 490,520 | $\mathbf{13.0 \pm 2.2}$ | Single-stage mix of adapters + synthetic data |
| **Adapters Only (All)** | 226,313 | $9.66 \pm 2.11$ | Math + Code + SWE adapted benchmarks |
| Adapters - Math only | 162,692 | $5.39 \pm 1.65$ | Mathematical reasoning conversions |
| Adapters - Code only | 31,960 | $6.29 \pm 1.65$ | Competitive programming conversions |
| Adapters - SWE only | 31,661 | $7.02 \pm 2.13$ | GitHub issue repair conversions |
| **Synthetic Only (All)** | 264,207 | $12.4 \pm 2.29$ | Seed-based + Skill-based synthetic tasks |
| Synthetic - Seed-based only | 124,366 | $6.18 \pm 1.91$ | Seed problem augmentations |
| Synthetic - Skill-based only | 139,841 | $12.4 \pm 2.38$ | 9-domain primitive skill compositions |
| **Synthetic Filtering Strategy** | | | |
| No filter | 264,207 | $\mathbf{12.4 \pm 2.29}$ | Retains failed and truncated trajectories |
| Complete-only | 104,603 | $6.74 \pm 2.20$ | Filters out unfinished runs |
| Success-only | 83,448 | $5.06 \pm 2.11$ | Filters out test-failing runs |
| **Curriculum Strategy** | | | |
| Two-stage Curriculum | - | $10.39 \pm 1.71$ | Adapters first, synthetic data second |

### Key Findings
- **Unsuccessful trajectories deliver vital supervision**: Enforcing success-only filtering degrades performance from 12.4% down to 5.06%. Retaining unsuccessful and partially completed rollouts provides essential negative samples and recovery traces, preventing the fine-tuned model from collapsing when encountering command line errors in deployment.
- **Skill-based generation unlocks zero-shot domain mastery**: Skill-based synthetic data alone achieves 12.4% on Qwen3-8B. Across fine-grained categories, it transforms base models scoring 0.0% in Data Querying, Model Training, and Debugging into competent agents scoring 60.0%, 50.0%, and 33.3% respectively on Nemotron-Terminal-32B.
- **Context length expansion yields diminishing returns**: Extending sequence context to 65,536 tokens via YaRN2 slightly degrades downstream performance (10.3% - 11.9%), demonstrating that high-quality terminal interactions are well-contained within 32k tokens, while extreme-length traces often represent uninformative looping behavior.

## Highlights & Insights
- **Pre-built container pooling decouples environments from task generation**: Substituting dynamic per-task Dockerfile synthesis with 9 standardized domain images eliminates container build crashes and drastically accelerates large-scale trajectory collection.
- **Data engineering overcomes parameter disparities**: Nemotron-Terminal-32B reaches 27.4% accuracy, outperforming the 480B parameter Qwen3-Coder (23.9%) and 120B GPT-OSS (18.7%), verifying that targeted interaction trajectories matter more than raw model scale for terminal agency.
- **Zero-LLM dataset adapters provide robust scaffolding**: Transforming existing math, code, and SWE benchmarks without LLM rewriting provides high-volume, cost-effective initial pre-training data that blends seamlessly with targeted synthetic tasks.

## Limitations & Future Work
- **Absence of reinforcement learning with environment execution feedback**: The present investigation focuses exclusively on supervised fine-tuning. Integrating verifiable terminal unit test execution signals into reinforcement learning (RL) represents an immediate next frontier for long-horizon planning.
- **Vulnerability to unfamiliar proprietary CLI utilities**: Performance remains constrained on complex tasks requiring interactive terminal tools or specialized graphical/TUI utilities outside the pre-configured domain environments.
- **Heuristic handling of stuck execution loops**: While retaining failed trajectories provides helpful error signal, runaway infinite loops and hanging processes need more principled early termination to avoid polluting token budgets with dead state traces.

## Related Work & Insights
- **vs Native Terminal-Bench Adapters**: Whereas initial adapters were engineered primarily for evaluation conversions, this study systematically analyzes their scaling properties, filtering bounds, and utility as training corpora for open models.
- **vs Multi-Agent Task Synthesis (Austin et al., Peng et al.)**: Multi-agent pipelines introduce heavy coordination latency and frequent environment build failures; Terminal-Task-Gen streamlines task generation into single-pass modular prompts paired with pre-built domain images for maximum stability.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First systematic public study of terminal agent data synthesis architectures and counterintuitive trajectory retention rules
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 8B, 14B, and 32B model scales with extensive data source and filtering ablations
- Writing Quality: ⭐⭐⭐⭐⭐ Clean structure, concise technical exposition, and thorough empirical transparency
- Value: ⭐⭐⭐⭐⭐ Releases models and extensive synthetic corpora, substantially lowering the barrier for open terminal agent development

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Efficient Scaling of LLM Training with Flexible Context Parallelism](https://en.papernotes.org/NeurIPS2026/llm_nlp/efficient_scaling_of_llm_training_with_flexible_context_parallelism/)
- [\[ACL 2025\] PlanGenLLMs: A Modern Survey of LLM Planning Capabilities](../../ACL2025/llm_nlp/plangenllms_planning_survey.md)
- [\[ACL 2025\] ConsistencyChecker: Tree-based Evaluation of LLM Generalization Capabilities](../../ACL2025/llm_nlp/consistencychecker_tree_evaluation.md)
- [\[AAAI 2026\] Collaborative LLM Numerical Reasoning with Local Data Protection](../../AAAI2026/llm_nlp/collaborative_llm_numerical_reasoning_with_local_data_protection.md)
- [\[ACL 2025\] LESA: Learnable LLM Layer Scaling-Up](../../ACL2025/llm_nlp/lesa_learnable_llm_layer_scaling-up.md)

</div>

<!-- RELATED:END -->

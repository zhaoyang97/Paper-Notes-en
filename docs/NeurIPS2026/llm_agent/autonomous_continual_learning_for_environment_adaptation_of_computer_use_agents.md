---
date: 2026-10-29
content_hash: 242996d369af99a1
description: '[NeurIPS 2026][LLM Agent][computer-use agents] Presents ACuRL, an autonomous
  curriculum reinforcement learning framework for computer-use agents that continuously
  adapts models to target environments without human data via capability-guided task
  generation and state-difference-based trajectory evaluation.'
tags:
- NeurIPS 2026
- LLM Agent
- computer-use agents
- continual learning
- reinforcement learning
- curriculum learning
- automatic evaluation
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/autonomous_continual_learning_for_environment_adaptation_of_computer_use_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/autonomous_continual_learning_for_environment_adaptation_of_computer_use_agents/) for clean math rendering, diagrams, and cross-venue search.

# Autonomous Continual Learning for Environment Adaptation of Computer-Use Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2602.10356](https://arxiv.org/abs/2602.10356)  
**OpenReview**: [https://openreview.net/forum?id=FHgXFf6vU1](https://openreview.net/forum?id=FHgXFf6vU1)  
**Code**: [https://github.com/OSU-NLP-Group/ACuRL](https://github.com/OSU-NLP-Group/ACuRL)  
**Area**: LLM Agent  
**Keywords**: computer-use agents, continual learning, reinforcement learning, curriculum learning, automatic evaluation  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/autonomous_continual_learning_for_environment_adaptation_of_computer_use_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/autonomous_continual_learning_for_environment_adaptation_of_computer_use_agents/)  

## TL;DR
Presents ACuRL, an autonomous curriculum reinforcement learning framework for computer-use agents that continuously adapts models to target environments without human data via capability-guided task generation and state-difference-based trajectory evaluation.

## Background & Motivation
With recent advancements in multimodal foundation models, computer-use agents (CUAs) designed to navigate operating systems, desktop applications, and web interfaces have emerged as a prominent frontier. State-of-the-art generalist agents, exemplified by Claude Computer Use and UI-TARS, demonstrate impressive mastery on established static benchmarks such as OSWorld and Mind2Web. However, outstanding performance on curated evaluation suites often fails to translate into real-world reliability. Digital applications in the wild are extraordinarily diverse, encompassing millions of desktop programs and complex software suites with interaction logic that exceeds pretraining corpora. Furthermore, real-world software is inherently non-static: continuous version upgrades, major interface overhauls, platform migrations across operating systems, and display resolution shifts cause catastrophic distribution drift, resulting in performance drops of up to 51% on identical tasks.

Addressing this shortfall through conventional supervised fine-tuning requires continuous human collection and annotation of domain-specific trajectories, an approach that is prohibitively costly and inherently unscalable. Meanwhile, modern data-free self-evolving paradigms developed for mathematical deduction and programmatic reasoning cannot be straightforwardly ported to computer-use domains. Crucially, computer-use tasks must be anchored in dynamic, multimodal software contexts, meaning that ungrounded task generation produces invalid or hallucinated goals. In addition, real desktop environments lack deterministic verifiers such as unit tests or ground-truth answer parsers; long interaction trajectories with multi-image histories introduce severe context bloat and visual ambiguity, making reliable reward formulation an immense hurdle.

To unlock fully autonomous environment adaptation without human data, agents must acquire environment priors directly through hands-on interaction and progressively calibrate training curricula against their evolving mastery. **Core idea: develop ACuRL, an autonomous curriculum reinforcement learning framework that grounds task generation in autonomous environment exploration and web-crawled context reviews, adjusts task difficulty dynamically across training iterations using capability feedback, and leverages CUAJudge—an automatic evaluator with initial-versus-final state difference analysis—to deliver reliable, verifiable reward signals under multi-turn GRPO.**

## Method

### Overall Architecture
ACuRL operates as a closed-loop, data-free continual learning system composed of four coordinated pillars: environment-grounded experience gathering, capability-tailored curriculum task synthesis, multi-turn reinforcement learning with multi-step policy optimization, and automated verification supported by an asynchronous, distributed execution infrastructure. The agent initially performs exploratory interactions within the target application while reviewing real-world user artifacts gathered from the web. Subsequently, during iterative reinforcement learning, an automatic evaluator audits task rollouts, computing empirical success rates that partition the current task pool into three difficulty tiers to steer subsequent task synthesis. The policy is optimized using multi-turn Group Relative Policy Optimization (GRPO), while an asynchronous environment manager decouples virtual machine lifecycle management from policy gradient computation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Target Software Environment & Web Contexts"] --> B["Environment Exploration & Context Review<br/>Acquiring interactive trajectories & context artifacts"]
    B --> C["Curriculum Task Generation<br/>Synthesizing progressive tasks across three difficulty tiers"]
    C --> D["Unified Environment Protocol & Preloading<br/>Batch VM orchestration & asynchronous parallel rollouts"]
    D --> E["CUAJudge Trajectory Evaluation<br/>Initial vs final state difference & key point verification"]
    E --> F["Multi-Turn Policy Optimization<br/>Multi-step GRPO updates with capability feedback"]
    F -->|Rollout success rate feedback| C
    F --> G["Continually Adapted Agent<br/>Specialized adaptation with cross-environment retention"]
```

### Key Designs

**1. Environment Exploration and Context Review: Grounding Task Synthesis in Interactive Priors**

Prior automated task generators for code or dialogue rely entirely on parametric knowledge, which predictably fails in desktop software whose internal functional trees and button arrangements are absent from pretraining corpora. To establish grounded generation, ACuRL structures experience collection into two dedicated stages. In Environment Exploration, the agent executes unconstrained, exploratory interaction sequences within the live software interface, recording state-action trajectories that catalogue clickable elements, modal dialogues, and functional paths. In Context Review, the framework collects diverse user-created artifacts via web crawling (e.g., cross-disciplinary slides, scientific documents, spreadsheets, and emails) and directs the agent to navigate through panels and views in a strictly read-only inspection mode. Conditioning the task generator on these multimodal trajectories prevents the synthesis of non-executable hallucinations, achieving a human-verified task validity rate of 94%.

**2. Capability-Driven Curriculum Task Generation: Dynamic Difficulty Scaling via Feedback**

Sampling from static task distributions frequently induces severe overfitting on trivial goals and zero-reward starvation on complex workflows. ACuRL resolves this by evaluating the agent across $m$ rollouts on each task $t_k^{(n)}$ at iteration $n$, deriving the empirical success rate $s_k^{(n)}$:

$$s_k^{(n)}=\frac{1}{m}\sum_{j=1}^{m}\mathbb{I}\!\left(y_{k,j}^{(n)}=1\right)$$

Using difficulty cutoffs $\delta_{\text{low}}=30\%$ and $\delta_{\text{high}}=70\%$, tasks are grouped into three distinct progression branches:
- **Easy Level ($s_k^{(n)} > 70\%$)**: Indicates that the agent has consolidated prerequisite functional primitives; the generator composes multi-skill variants, adds operational constraints, and expands the temporal horizon.
- **Medium Level ($30\% \le s_k^{(n)} \le 70\%$)**: Captures the optimal learning regime for relative advantage estimation in GRPO (where intra-group variance is maximized around 50% success); the generator preserves core interaction patterns while diversifying user personas, layout topologies, and contextual artifacts.
- **Hard Level ($s_k^{(n)} < 30\%$)**: Reflects out-of-reach complexity; the generator applies hierarchical decomposition to isolate core sub-goals, producing scaffolded subtasks that build essential intermediate capabilities.

**3. CUAJudge Automatic Evaluator: Initial-versus-Final State Difference and Grounded Verification**

Providing dependable reward signals over long-horizon desktop trajectories requires fine-grained software state auditing rather than shallow surface checks. CUAJudge augments visual evaluation through two foundational components. First, State Difference Analysis directly contrasts the initial environment capture with the terminal screenshot, isolating net document transformations, cell modifications, and visual edits to immediately eliminate zero-progress trajectories. Second, Evidence-grounded Key Point Verification decomposes high-level user commands into atomic, verifiable criteria, obligating the evaluator to bind each boolean decision to concrete supporting actions and step-specific screenshots. By routing intermediate screenshot filtering through an efficient vision-language model (Qwen3-VL-8B) instead of proprietary APIs, CUAJudge decreases evaluation expenditure by 5x while securing 87.5% agreement with rule-based benchmarks and 93.7% agreement with human judges on on-policy trajectories.

**4. Multi-Turn GRPO Adaptation and Asynchronous High-Throughput Infrastructure**

ACuRL scales Group Relative Policy Optimization to multi-turn multimodal interaction by framing each episode as an action sequence over multiple decision steps. For a group of $G$ sampled trajectories $\{\tau^{(i)}\}_{i=1}^G$ under task $I$, the policy minimizes the token-clipped surrogate objective:

$$\mathcal{L}(\theta)=-\frac{1}{G}\sum_{i=1}^{G}\frac{1}{T^{(i)}}\sum_{t=1}^{T^{(i)}}\frac{1}{|a_{t}^{(i)}|}\sum_{k=1}^{|a_{t}^{(i)}|}\Big[\min\big(r_{t,k}^{(i)}(\theta)\hat{A}^{(i)},\mathrm{clip}(r_{t,k}^{(i)}(\theta),1-\epsilon,1+\epsilon)\hat{A}^{(i)}\big)-\beta D_{\mathrm{KL}}(\theta)\Big]$$

where the trajectory advantage $\hat{A}^{(i)}$ is computed from CUAJudge outcome rewards normalized across the group. To resolve VM provisioning bottlenecks where system resets stall GPU compute for 5 to 10 minutes, ACuRL deploys a unified IP-based environment management protocol with asynchronous preloading: background workers spin up clean virtual machine snapshots for step $t+1$ concurrently while the policy gradient update proceeds on GPUs. Completed rollout trajectories are asynchronously streamed to independent evaluation workers, achieving a 3x to 5x boost in overall training throughput.

### Loss & Training
Policy optimization is performed with strict on-policy rollouts across 3 iterations on an 8x NVIDIA H100 node connected to a 96-core CPU server maintaining 128 virtual machines. Each iteration comprises 75 optimization steps using batch size 16, group size $G=8$, and a learning rate of $1\times 10^{-6}$. In alignment with recent reasoning RL setups, the explicit KL term is omitted and a larger clipping ratio $\epsilon=0.28$ is utilized. To accommodate growing task complexity, maximum interaction steps and context lengths scale dynamically: 15 steps (13,000 tokens) in iteration 1, 20 steps (15,000 tokens) in iteration 2, and 25 steps (17,000 tokens) in iteration 3. Action history is constrained to the two most recent visual observations to prevent out-of-memory errors.

## Key Experimental Results

### Main Results
Evaluation spans six diverse desktop environments across OSWorld, OfficeWorld, and ScienceBoard: office productivity suites (LibreOffice Impress, Calc, Writer), an email client (Thunderbird), and specialized scientific applications (KAlgebra, Celestia).

| Backbone Model | Adaptation Path / Environment Setup | Impress | Calc | Writer | Thunderbird | KAlgebra | Celestia | Overall Mean |
|---|---|---|---|---|---|---|---|---|
| **UI-TARS-1.5-7B** | Base Agent (Zero-shot) | 31.1 | 6.5 | 15.7 | 35.5 | 10.8 | 17.2 | 19.5 |
| | Impress Specialist (Iter 3) | 40.7 | 5.9 | 20.9 | 40.0 | 12.9 | 23.2 | 23.9 |
| | KAlgebra Specialist (Iter 3) | 30.8 | 5.3 | 16.9 | 48.9 | 28.0 | 14.2 | 24.0 |
| | Impress → Calc → KAlgebra | 33.9 | 6.6 | 23.3 | 51.1 | 16.1 | 24.2 | 25.9 |
| **Qwen3-VL-8B** | Base Agent (Zero-shot) | 27.0 | 15.3 | 18.9 | 51.1 | 9.7 | 10.1 | 22.0 |
| | Impress Specialist (Iter 3) | 39.2 | 14.0 | 24.9 | 64.5 | 17.2 | 11.1 | 28.5 |
| | Calc Specialist (Iter 3) | 33.0 | 24.2 | 26.5 | 62.2 | 10.8 | 11.1 | 28.0 |
| | Impress → Calc | 35.9 | 15.5 | 22.9 | 70.0 | 17.8 | 13.7 | 29.3 |
| | Impress → KAlgebra → Calc → Celestia | 33.9 | 19.3 | 22.5 | 71.1 | 25.8 | 16.2 | 31.5 |
| | Impress → KAlg → Calc → Celestia → Writer | 37.3 | 18.7 | 25.7 | 66.7 | 24.7 | 17.2 | **31.7** |

When evaluated under environmental shifts on Calc, ACuRL dramatically mitigates degradation: after three iterations of adaptive training, success rates improve by 145% under OS migration from Ubuntu to Windows, up to 145% under major software version upgrades, and by 77% under display resolution downscaling.

### Ablation Study
The ablation experiments in LibreOffice Impress validate the individual contributions of iterative policy training, curriculum-driven task synthesis, and state-difference evaluation modules.

| Configuration | Iter 1 (%) | Iter 2 (%) | Iter 3 (%) | Description & Impact |
|---|---|---|---|---|
| **ACuRL (Full Framework)** | 34.2 | 38.8 | **40.7** | Progressive curriculum with iterative feedback |
| **w/o Iterative Training (Fixed Iter 1 pool)** | 34.2 | 34.0 (-4.8) | 32.6 (-8.1) | Training continuously on a static task set induces overfitting |
| **w/o Curriculum Learning (Random tasks)** | 29.8 (-4.4) | 33.6 (-5.2) | 36.4 (-4.3) | Unaligned task difficulty retards learning rate |
| **CUAJudge Overall Agreement** | 87.5% | - | - | Full evaluator agreement across 1,444 trajectories |
| **└ w/o State Difference Analysis** | 86.0% | - | - | Eliminating initial-final comparison drops recall from 86.4% to 76.1% |

### Key Findings
- **Curriculum-driven task synthesis prevents policy collapse**: Training on a static task pool without iterative difficulty scaling leads to performance saturation at step 75 and severe degradation thereafter (dropping from 34.2% to 32.6%), confirming that progressive task renewal is vital to forestall policy overfitting.
- **Positive cross-environment transfer suppresses catastrophic forgetting**: Continual adaptation on a single application transfers beneficially to unvisited domains sharing high-level interaction paradigms (e.g., Impress training elevates Writer performance by +5.2% and Thunderbird by +4.5%). Sequentially training across 5 environments lifts the overall average from 22.0% to 31.7%.
- **Sparsity and layer-wise asymmetry explain stable retention**: Analysis of parameter update sparsity ($\varepsilon=10^{-5}$) reveals that ~80% of parameters remain completely unchanged during RL. Moreover, the vision encoder undergoes heavy adaptation in early perceptual layers while stabilizing at depth, whereas the LLM backbone displays virtually zero updates in the first two layers and concentrates adjustments in upper reasoning layers. This structural sparsity prevents catastrophic forgetting of foundational capabilities.

## Highlights & Insights
- **Autonomous, human-free adaptation paradigm**: Establishes a complete cycle linking unconstrained visual exploration, document context crawling, three-tier curriculum synthesis, and multi-turn RL, providing an actionable roadmap for self-evolving digital agents.
- **Asymmetric sparse adaptation dynamics**: Discovers and quantifies that visual encoders adapt from bottom to top while language backbones adapt in higher semantic layers, providing empirical evidence that parameter sparsity acts as an intrinsic defense against forgetting.
- **Cost-effective and robust CUA reward engineering**: The combination of initial-final state delta checks and evidence-bound key point scoring—partially offloaded to open-source vision backbones—achieves human-level evaluation fidelity at a modest computational cost of ~$0.48 per training step.

## Limitations & Future Work
- **Reliance on frontier proprietary LLMs for task synthesis**: While open-source models like Qwen3-VL-8B can support generation, maximum capability still benefits from GPT-5; enabling weaker native agents (such as UI-TARS) to autonomously generate high-quality curricula remains an open frontier.
- **Dominance of planning and verification failure modes**: Root-cause analysis on failure cases reveals that 37% of errors stem from knowledge/planning deficiencies and 30.4% from premature termination, underscoring that self-monitoring and high-level decomposition remain the primary bottlenecks.
- **Operating system safety constraints**: Autonomous exploration inside unconstrained operating systems poses substantial risks of accidental data deletion or persistent system alterations, requiring strictly sandboxed virtual machine checkpoints for execution.

## Related Work & Insights
- **vs. SEAgent (Sun et al., 2025b)**: SEAgent relies on supervised fine-tuning followed by ~1,000 single-turn RL steps within a single static environment. ACuRL demonstrates superior performance in only 225 steps under an end-to-end multi-turn formulation that scales across evolving multi-environment trajectories.
- **vs. WebRL (Qi et al., 2025) & DigiRL (Bai et al., 2024)**: Existing curriculum RL frameworks are tailored for shallow web forms or mobile app interactions. ACuRL addresses desktop operating systems with deep document state changes, introducing holistic state-difference verification.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers an end-to-end autonomous continual learning framework for CUAs with a capability-driven three-tier curriculum and multimodal state-difference evaluation.]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensively validated across 6 environments with intra- and cross-environment benchmarks, environmental drift stress tests, parameter sparsity analysis, and failure breakdowns.]
- Writing Quality: ⭐⭐⭐⭐⭐ [Logically coherent, methodologically rigorous, and supported by thorough technical appendices and clear conceptual diagrams.]
- Value: ⭐⭐⭐⭐⭐ [Provides a crucial blueprint and infrastructure reference for deploying computer-use agents in dynamic, long-lived desktop software ecosystems.]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] MacArena: Benchmarking Computer Use Agents on an Online macOS Environment](../../ICML2026/llm_agent/macarena_benchmarking_computer_use_agents_on_an_online_macos_environment.md)
- [\[NeurIPS 2026\] EvoCUA: Evolving Computer Use Agents via Learning from Scalable Synthetic Experience](evocua_evolving_computer_use_agents_via_learning_from_scalable_synthetic_experie.md)
- [\[ICLR 2026\] Test-Time Adaptation for LLM Agents via Environment Interaction](../../ICLR2026/llm_agent/test-time_adaptation_for_llm_agents_via_environment_interaction.md)
- [\[NeurIPS 2026\] Computer Use at the Edge of the Statistical Precipice](https://en.papernotes.org/NeurIPS2026/llm_agent/computer_use_at_the_edge_of_the_statistical_precipice/)
- [\[NeurIPS 2026\] CAMELS Can Use Computers Too: System-Level Security for Computer Use Agents](camels_can_use_computers_too_system_level_security_for_computer_use_agents.md)

</div>

<!-- RELATED:END -->

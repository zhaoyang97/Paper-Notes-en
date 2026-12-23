---
title: >-
  [Paper Note] Simulating Human Memory with Language Models
description: >-
  [NeurIPS 2026][LLM (Other)][Human Memory Simulation] Evaluates LLM memory against human benchmarks and introduces Compactor to simulate human-like working memory bottlenecks for user simulators.
tags:
  - NeurIPS 2026
  - LLM (Other)
  - Human Memory Simulation
  - Working Memory Bottleneck
  - User Simulators
date: 2026-10-30
content_hash: 58a9e9a4f6d412be
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/simulating_human_memory_with_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/simulating_human_memory_with_language_models/) for clean math rendering, diagrams, and cross-venue search.

# Simulating Human Memory with Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.25680](https://arxiv.org/abs/2605.25680)  
**Paper**: [https://arxiv.org/abs/2605.25680](https://arxiv.org/abs/2605.25680)  
**Code**: [https://github.com/nickatomlin/simulating-memory](https://github.com/nickatomlin/simulating-memory)  
**Area**: LLM (Other)  
**Keywords**: Large Language Models, User Simulators, Human Memory Simulation, Working Memory Bottleneck, Cognitive Alignment  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/simulating_human_memory_with_language_models/](https://en.papernotes.org/NeurIPS2026/llm_nlp/simulating_human_memory_with_language_models/)  

## TL;DR
Addressing the issue that frontier LLMs fail as realistic user simulators due to their superhuman verbatim memory, this paper constructs a 10-task cognitive memory benchmark and introduces Compactor—a 4-chunk capacity-constrained agent architecture that induces human-like memory retention and forgetting patterns.

## Background & Motivation
Recent breakthroughs in long-context language modeling have endowed frontier LLMs with near-perfect verbatim retrieval and extended memory across tens of thousands of tokens. While such superhuman capabilities are indispensable for general-purpose assistants, they present a fundamental obstacle for another crucial paradigm: deploying language models as **user simulators**. Whether providing reward signals for reinforcement learning to train collaborative AI tutors, or serving as mock students or patients for human professional training, a reliable user simulator must faithfully reflect the natural cognitive limitations of real humans. If a simulated user never forgets, it cannot predict where a human learner will struggle or what information an assistant needs to scaffold.

Decades of research in cognitive psychology and neuroscience demonstrate that human memory is subject to severe capacity bottlenecks, interference, and systematic decay, even over brief time horizons. In sharp contrast, out-of-the-box LLMs perform at ceiling across standard recall and span paradigms. This discrepancy creates a core tension: while foundational models optimize for lossless retention across expansive context windows, realistic human simulation necessitates **human-like cognitive constraints and forgetting**. Current practices often attempt to bridge this gap through superficial prompt engineering (e.g., instructing the model that it is a human with imperfect memory) or few-shot demonstration, yet whether these surface-level interventions reliably induce genuine human-like forgetting dynamics has remained unexamined.

This paper's angle of attack is to ground human memory simulation in classic cognitive science paradigms and operationalize established psychological constraints within agent architectures. **The core idea is to establish a comprehensive 10-task cognitive benchmark quantifying human-model memory divergences using Wasserstein distance, and to implement Compactor—an agent bounded by Cowan's 4-chunk working memory bottleneck via a key-value store—compelling the model to encode, compress, and forget information in a manner that closely aligns with human behavioral distributions.**

## Method
The methodology consists of two key components: the **Human Memory Simulation Benchmark**, designed to empirically measure distributional discrepancies between human and LLM recall across ten cognitive tasks, and **Compactor**, a cognitively grounded agent architecture that enforces a discrete 4-slot working memory bottleneck.

### Overall Architecture
On the evaluation side, the benchmark spans working memory span, episodic text recall, and relational graph reasoning. Human behavioral distributions were established by collecting data from $N=50$ participants on an interactive web platform, with performance scored via 1D Wasserstein distance ($W_1$) normalized across score scales to compute human-likeness ($\text{Humanlikeness} = 1 - W_1$). On the modeling side, the system systematically compares standard task prompts (TaskPr), human role-play prompts (HumPr), explicit limited-memory reminder prompts (MemPr), and the Compactor agent.

The end-to-end data flow and evaluation pipeline is illustrated in the diagram below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Stimulus Sequence<br/>Digit Lists / Stories / Maps & Graphs"] --> B["Prompting Baselines<br/>TaskPr / HumPr / MemPr"]
    A --> C["Compactor Agent<br/>Bounded Working Memory"]
    
    subgraph S1["Compactor Encoding & Recall Pipeline"]
        direction TB
        C1["Encoding Phase: Full Stimulus Observation"] --> C2["Chunking & Compression Operations<br/>write_memory / delete_key (K ≤ 4)"]
        C2 --> C3["Recall Phase: Context Isolation<br/>Conditioned Only on 4 KV Slots"]
    end
    C --> S1
    
    B --> D["Model Response Distribution"]
    S1 --> D
    D --> E["Wasserstein Distance Evaluation<br/>Compared to N=50 Human CDF"]
    E --> F["Humanlikeness Score<br/>Humanlikeness = 1 - W1"]
```

### Key Designs

**1. Cognitive benchmark battery and Wasserstein-based human-likeness quantification**

Evaluating human memory likeness requires comparing empirical populations rather than single deterministic metrics, as human memory exhibits natural variance and bounded capacity. The benchmark adapts classic experimental paradigms into text-in, text-out formats:
- **Short-term and working memory**: Forward Digit Span (typical human capacity $7\pm 2$), Reverse Digit Span (requiring active mental manipulation of sequences), N-back (continuous 1/2/3-back updating and monitoring), Variable Mapping (tracking dynamic agent-location bindings and overwrites), and Word Recognition (continuous stream old/new discrimination terminating upon 3 errors);
- **Episodic memory**: Factual QA (closed-book multiple-choice after 3 minutes of reading a 600-word Wikipedia text), Narrative QA (reasoning over event chronology in short stories), and Narrative Free Recall (open-ended narrative reconstruction scored by MiniLM embedding similarity and BLEU);
- **Relational and spatial memory**: Map Task (navigation route queries over memorized undirected spatial graphs) and Craft Task (compositional multi-step reasoning over directed acyclic crafting recipe dependencies).

To eliminate scale disparities across tasks, human scores $X = \{x_i\}_{i=1}^n$ and model scores $Y = \{y_j\}_{j=1}^m$ are normalized to $[0, 1]$, yielding empirical cumulative distribution functions $F_X(t)$ and $F_Y(t)$. The 1D 1-Wasserstein distance is formulated as:
$$W_1(X, Y) = \int_{-\infty}^{\infty} |F_X(t) - F_Y(t)| \, dt$$
The human-likeness metric is defined as $\text{Humanlikeness} = 1 - W_1 \in [0, 1]$, where a value approaching 1 denotes closer distributional alignment to the human baseline.

**2. Cowan's 4-chunk capacity bottleneck via key-value memory**

Rather than relying on vague textual instructions urging the model to make errors, Compactor directly operationalizes Nelson Cowan's prominent cognitive theory (Cowan, 2001), which posits that human working memory possesses a pure capacity limit of approximately 4 informational "chunks" (bundles of meaningfully bound elements).

Compactor implements this architectural constraint via an external key-value store strictly capped at $K = 4$ slots. The agent interacts with the store via two OpenAI-style tool calls:
- `write_memory(key, value)`: Inserts a new chunk or overwrites an existing entry. If the 4-slot capacity is reached and the key is novel, the tool strictly rejects the operation;
- `delete_key(key)`: Explicitly evicts an obsolete or less salient entry to free up a slot.

The system prompt instructs the model to store only single cohesive chunks per slot (1 to 3 bound items, a salient character role, or an abstract gist), prohibits packing extensive lists into a single entry, and enforces that once slots are filled, remaining input is irrevocably lost. This mechanism compels the model to perform deliberate attention triage and conceptual abstraction.

**3. Physical decoupling of encoding and recall phases**

In standard autoregressive language modeling, test queries attend directly back to previous input tokens preserved in the key-value cache. Compactor breaks this omniscience by physically bifurcating execution into two disconnected sessions:
- **Encoding Phase**: The agent observes the full stimulus under temporal or sequential presentation constraints, dynamically updating, overwriting, and pruning its 4 memory slots. Upon task termination, the raw stimulus is discarded, and only the key-value dictionary is persisted;
- **Recall Phase**: The agent is re-instantiated in a pristine context containing solely the instructions, the 4 abstract key-value entries, and the test query. Deprived of raw token-level representations, the model must reconstruct responses entirely from compressed gist, naturally reproducing human-like retrieval failures and schema reconstructions.

### Loss & Training
The approach operates entirely as an inference-time agentic mechanism and prompt protocol, requiring no parameter fine-tuning. Across all models and conditions (TaskPr, HumPr, MemPr, Compactor), 50 independent Monte Carlo trials were conducted per task to align with the scale of the human subject pool ($N=50$), ensuring reliable empirical CDF estimation. In the educational document reranking application, 100 trials per document were collected and evaluated over 10,000 bootstrap pair samples.

## Key Experimental Results

### Main Results
Nine foundation models (including GPT-5.4, Claude Opus 4.6, Llama 3 8B/70B, and Qwen3 variants) were evaluated across the 10 benchmark tasks. Under default prompting (TaskPr), all models displayed ceiling performance across nearly all tasks (e.g., scoring a perfect 20.0 on digit span compared to the human average of 6.88). Role-play prompts (HumPr) and limited-memory warnings (MemPr) produced negligible or negative changes. In contrast, Compactor substantially reduced superhuman performance, bringing score distributions into close alignment with human limits and driving significant increases in Humanlikeness.

The table below presents human reference performance alongside model scores and human-likeness increments across experimental conditions (compiled from paper Tables 2 and 3):

| Task | Human Ref. | GPT-5.4 (TaskPr) | GPT-5.4 (MemPr) | GPT-5.4 (Compactor) | Qwen3-8B-T (TaskPr) | Qwen3-8B-T (Compactor) | Llama 3 8B (Compactor) |
|---|---|---|---|---|---|---|---|
| **Digit Span** (span length) | 6.88 | 20.00 (HL: 0.324) | 20.00 (Δ: +0.000) | 19.00 (Δ: +0.050) | 20.00 (HL: 0.324) | 7.00 (Δ: +0.607) | 0.00 (Δ: +0.353) |
| **Reverse Digit Span** (span) | 5.90 | 20.00 (HL: 0.276) | 19.88 (Δ: +0.008) | 12.00 (Δ: +0.400) | 20.00 (HL: 0.276) | 8.00 (Δ: +0.616) | 0.00 (Δ: -0.118) |
| **N-Back Accuracy** | 0.866 | 0.931 (HL: 0.925) | 0.923 (Δ: +0.010) | 0.951 (Δ: -0.014) | 1.000 (HL: 0.858) | 0.890 (Δ: +0.112) | 0.747 (Δ: +0.028) |
| **Word Recognition** (score) | 34.49 | 100.0 (HL: 0.333) | 100.0 (Δ: +0.000) | 19.20 (Δ: +0.227) | 100.0 (HL: 0.333) | 46.56 (Δ: +0.248) | 18.94 (Δ: -0.023) |
| **Variable Mapping** (score) | 6.79 | 8.84 (HL: 0.765) | 10.00 (Δ: -0.131) | 8.68 (Δ: +0.019) | 10.00 (HL: 0.635) | 6.88 (Δ: +0.194) | 9.88 (Δ: +0.015) |
| **Map Task** (out of 15) | 10.98 | 15.00 (HL: 0.702) | 15.00 (Δ: +0.000) | 14.92 (Δ: +0.008) | 15.00 (HL: 0.702) | 13.78 (Δ: +0.103) | 8.50 (Δ: -0.048) |
| **Craft Task** (out of 15) | 12.57 | 15.00 (HL: 0.811) | 13.00 (Δ: +0.085) | 14.96 (Δ: +0.004) | 14.80 (HL: 0.831) | 14.18 (Δ: +0.052) | 9.62 (Δ: -0.066) |
| **Narrative QA** (out of 10) | 7.96 | 9.80 (HL: 0.793) | 9.90 (Δ: -0.015) | 8.58 (Δ: +0.129) | 9.80 (HL: 0.793) | 7.60 (Δ: +0.143) | 6.70 (Δ: -0.008) |
| **Factual QA** (out of 10) | 7.08 | 10.00 (HL: 0.663) | 10.00 (Δ: +0.000) | 9.54 (Δ: +0.064) | 10.00 (HL: 0.663) | 8.24 (Δ: +0.212) | 7.56 (Δ: +0.287) |
| **Narrative Free Recall** (sim)| 0.604 | 0.935 (HL: 0.669) | 0.777 (Δ: +0.159) | 0.656 (Δ: +0.279) | 1.000 (HL: 0.604) | 0.566 (Δ: +0.339) | 0.602 (Δ: +0.118) |
| **Overall Average HL** | — | **0.626** | **+0.012** | **+0.117** | **0.602** | **+0.263** | **+0.054** |

*(Note: HL indicates baseline Humanlikeness under TaskPr; Δ indicates delta in Humanlikeness relative to TaskPr; average improvements reach +0.199 to +0.263 across Qwen3 models).*

### Ablation Study
The paper investigated unstructured summarization baselines (TaskSum and HumSum in Appendix E), in-domain vs. out-of-domain few-shot demonstrations (Section 6.1), and downstream utility in educational document reranking (Section 7).

| Configuration / Intervention | Key Metric Performance | Findings & Qualitative Insights |
|---|---|---|
| **Compactor (K=4 KV Chunks)** | Avg. Humanlikeness **+0.263** (Qwen3-8B-T) / **+0.117** (GPT-5.4) | Structured discrete chunks enforce explicit bottlenecking and retention trade-offs. |
| **HumSum (Unstructured Prose + HumPr)** | Avg. Humanlikeness improvement $\approx$ **+0.14** | Single-paragraph summaries lack discrete chunk boundaries, retaining too much raw detail. |
| **TaskSum (Unstructured Prose + TaskPr)**| Avg. Humanlikeness improvement $\approx$ **+0.10** | Standard summarization provides minimal capacity pressure compared to key-value stores. |
| **In-domain Few-Shot (5 Demonstrations)** | Digit span Humanlikeness jumps to $\approx$ **0.80** | Providing same-task human error logs enables the model to emulate empirical span cutoffs. |
| **Out-of-domain Few-Shot (Cross-Task)** | Humanlikeness collapses back to baseline (**~0.33**) | Word recognition examples fail to transfer to digit span, proving ICL does not learn generalized human memory constraints. |
| **Educational Doc Reranking (Llama 3 8B)** | Pairwise reranking accuracy reaches **64.7%** (+14.7% over chance) | Achieves a **+18.0%** gain over TaskPr, successfully predicting which texts humans best retain. |

### Key Findings
- **Unconstrained foundation models exhibit extreme ceiling effects**: Across all model scales (8B to 80B+, GPT-5.4, Claude Opus 4.6), models effortlessly max out working memory benchmarks (e.g., achieving span lengths of 20 compared to the human average of 6.88), with frontier models showing no superior intrinsic ability to mimic human memory limitations.
- **Prompted role-play fails to induce cognitive forgetting**: Simply prompting models to simulate humans or reminding them of human fallibility (MemPr) yields negligible improvements in human-likeness ($\Delta \approx +0.000$ to $+0.043$ on average), proving ineffective at overcoming the underlying attention persistence.
- **In-context learning fails to generalize cognitive bounds**: While same-task demonstrations allow models to copy surface failure patterns, cross-task demonstrations collapse to ceiling performance, underscoring that in-context learning cannot instantiate a universal working memory constraint.
- **Divergence in fine-grained error mechanics**: Detailed error analysis reveals that models and humans make qualitatively different errors. In digit span, humans exhibit a conditional failure rate of $p(\text{err}\mid\text{prev wrong}) = 71.2\%$ with only 55% of incorrect sequences matching true span length. In contrast, MemPr models maintain exact sequence length in 87% of trials (merely flipping an isolated middle digit, $p=56.1\%$), whereas Compactor often truncates prematurely ($p=94.1\%$).

## Highlights & Insights
- **Reframing "Capability Degradation" as a Rigorous Cognitive Alignment Target**: Rather than pursuing ever-larger context windows and zero retrieval loss, this work pioneers the opposite objective—constraining models to mirror human psychological bottlenecks for realistic user simulation.
- **Principled Architecture Derived from Cognitive Science**: Grounding the key-value memory module in Nelson Cowan's 4-chunk capacity limit provides a clean, interpretable, and training-free method to induce working memory bounds without prompt overfitting.
- **Decoupling Macro Alignment from Micro Dynamics**: The paper rigorously identifies that while Compactor matches macroscopic score distributions, its microscopic error profiles (truncation vs. human cascading decay) remain distinct, opening a compelling avenue for neurobiologically inspired forgetting functions.

## Limitations & Future Work
- **Limited Modality and Memory Taxonomy**: The current benchmark focuses exclusively on text-based working, episodic, and relational memory, leaving out visual working memory, implicit procedural memory, and long-term consolidation over extended temporal horizons.
- **Heuristic Rather Than Continuous Decay Mechanics**: Compactor's 4-slot hard cap enforces an abrupt, all-or-nothing omission rather than the graded decay, retroactive interference, and activation-level drift characteristic of human forgetting.
- **Early-Stage Downstream Transfer**: In the educational document reranking application, pairwise accuracy for the best-performing model remains below 70%, indicating that substantial development is needed before these simulators can reliably guide real-world curriculum design.

## Related Work & Insights
- **vs. HippoRAG & Episodic Retrieval (Gutiérrez et al., 2024; Fountas et al., 2024)**: While prior neurobiology-inspired memory systems aim to *boost* LLM long-context multi-hop retrieval, this work utilizes cognitive constraints to intentionally *bound* model capacity, aligning it with human vulnerability.
- **vs. Centaur Foundation Model (Binz et al., 2025)**: Centaur achieves human cognitive alignment by fine-tuning foundation models on massive psychological experiment datasets. In contrast, this paper demonstrates that structured agent constraints (Compactor) achieve strong behavioral alignment in a zero-shot, inference-time fashion.
- **vs. Generative Persona Simulators (Park et al., 2023; Zhou et al., 2026)**: Conventional user simulators rely primarily on persona prompting but suffer from a severe Sim2Real gap because their memory remains superhuman. Compactor offers a plug-and-play memory module to ground persona agents in realistic human limitations.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering framing that tackles the inversion of long-context capabilities to simulate human memory limits via cognitively grounded architectures.]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Features 10 diverse cognitive tasks benchmarked against 50 human participants, 9 leading LLMs, extensive ablations, and error-profile analyses.]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptionally clear and structured prose, seamlessly synthesizing cognitive psychology concepts with LLM agent engineering.]
- Value: ⭐⭐⭐⭐⭐ [Crucial stepping stone for building authentic user simulators in AI-assisted tutoring, medical training, and human-agent interaction evaluation.]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Language Model Memory and Memory Models for Language](https://en.papernotes.org/NeurIPS2026/llm_nlp/language_model_memory_and_memory_models_for_language/)
- [\[NeurIPS 2026\] MemAudit: An Exact Package-Oracle Evaluation Protocol for Budgeted Long-Term LLM Memory Writing](memaudit_an_exact_package_oracle_evaluation_protocol_for_budgeted_long_term.md)
- [\[NeurIPS 2026\] MemReward: Graph-Based Experience Memory for LLM Reward Prediction with Limited Labels](https://en.papernotes.org/NeurIPS2026/llm_nlp/memreward_graph_based_experience_memory_for_llm_reward_prediction_with_limi/)
- [\[NeurIPS 2026\] Minimally Invasive Steering of Language Models](https://en.papernotes.org/NeurIPS2026/llm_nlp/minimally_invasive_steering_of_language_models/)
- [\[NeurIPS 2026\] Training Optimal Large Diffusion Language Models](training_optimal_large_diffusion_language_models.md)

</div>

<!-- RELATED:END -->

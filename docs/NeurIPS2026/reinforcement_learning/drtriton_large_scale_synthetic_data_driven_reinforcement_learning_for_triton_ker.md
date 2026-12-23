---
title: >-
  [Paper Note] DRTriton: Large-Scale Synthetic Data Driven Reinforcement Learning for Triton Kernel Generation
description: >-
  [NeurIPS 2026][Reinforcement Learning][Triton Kernel Generation] DRTriton establishes a scalable framework that synthesizes shape-valid PyTorch programs via the CSP-DAG algorithm and employs curriculum reinforcement learning with decoupled correctness and speed rewards (DRPO), enabling a 7B language model to achieve speedups on 92% of KernelBench Level 2 tasks.
tags:
  - "NeurIPS 2026"
  - "Reinforcement Learning"
  - "Triton Kernel Generation"
  - "Synthetic Data"
  - "Constraint Satisfaction Problem"
  - "Decoupled Reward Policy Optimization"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/drtriton_large_scale_synthetic_data_driven_reinforcement_learning_for_triton_ker/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/drtriton_large_scale_synthetic_data_driven_reinforcement_learning_for_triton_ker/) for clean math rendering, diagrams, and cross-venue search.

# DRTriton: Large-Scale Synthetic Data Driven Reinforcement Learning for Triton Kernel Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2603.21465](https://arxiv.org/abs/2603.21465)  
**Area**: Reinforcement Learning  
**Keywords**: Triton Kernel Generation, Reinforcement Learning, Synthetic Data, Constraint Satisfaction Problem, Decoupled Reward Policy Optimization  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/drtriton_large_scale_synthetic_data_driven_reinforcement_learning_for_triton_ker/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/drtriton_large_scale_synthetic_data_driven_reinforcement_learning_for_triton_ker/)  

## TL;DR
DRTriton establishes a scalable framework that synthesizes shape-valid PyTorch programs via the CSP-DAG algorithm and employs curriculum reinforcement learning with decoupled correctness and speed rewards (DRPO), enabling a 7B language model to achieve speedups on 92% of KernelBench Level 2 tasks.

## Background & Motivation
The surging demand for generative AI workloads has driven the computing industry toward highly optimized GPU kernels to slash serving latency and inference costs. However, engineering efficient CUDA kernels remains extremely demanding even for seasoned systems experts; for example, developing foundational libraries like FlashAttention required years of specialized manual tuning. With new model architectures and operator combinations emerging at a rapid pace, manual kernel engineering cannot keep pace with the throughput required by modern research and deployment. Although domain-specific languages like Triton have reduced development complexity with Pythonic abstractions, authoring high-performance Triton kernels still demands profound mastery of GPU architecture, memory coalescing, and iterative trial-and-error.

While recent advances in Large Language Models (LLMs) show potential in automating code generation, both leading proprietary frontier models (such as GPT-5.2 and Claude-Sonnet-4.5) and open models regularly fail to produce efficient and correct Triton kernels from PyTorch references. Prior specialized systems (such as AutoTriton and TritonRL) attempt to bridge this divide by training on paired PyTorch-Triton examples mined from public repositories. However, these paradigms are severely bottlenecked by limited dataset scale (typically around 10k–14k real-world samples) and uncontrollable complexity. When training with sparse binary rewards under traditional reinforcement learning, presenting complex computation graphs prematurely causes models to fail compilation or produce numerical divergence, trapping policy optimization in persistent zero-reward feedback loops and wasting valuable training compute.

This paper tackles these bottlenecks by dispensing with the reliance on scarce real-world code repositories, instead formulating program generation from first principles. **Core idea: uniformly sample syntactically and dimensionally valid PyTorch computational graphs using a Constraint Satisfaction Problem over Directed Acyclic Graphs (CSP-DAG), train the model from simple to complex operator fusions via curriculum reinforcement learning with decoupled correctness and speed rewards (DRPO), and decompose complex programs via test-time search to discover optimal hybrid kernel compositions.**

## Method

### Overall Architecture
DRTriton converts arbitrary PyTorch computation graphs into high-performance, numerically equivalent Triton kernels through a four-phase learning and inference pipeline: synthetic data generation, supervised fine-tuning (SFT) warmup, curriculum reinforcement learning, and test-time compositional search. First, the CSP-DAG algorithm constructs valid directed acyclic computation graphs across 61 fundamental PyTorch operators and solves tensor shape and global compute constraints using an off-the-shelf constraint programming solver. Second, an SFT warmup on 2,026 Level 1 (single-operator) synthetic programs bootstraps basic Triton syntax and launch configuration capabilities. Third, the model undergoes curriculum reinforcement learning across progressive difficulty tiers using Decoupled Reward Policy Optimization (DRPO), guided by a rigorous multi-stage Triton verifier. Finally, for complex multi-operator programs at test time, an efficient test-time search algorithm partitions the graph into candidate fragments, evaluates verified Triton replacements, and selects the fastest composite execution plan.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Operator Pool & Specifications<br/>61 PyTorch operators + FLOPs/Size bounds"] --> B["CSP-DAG Program Synthesis<br/>DAG topology sampling + CP-SAT tensor shape solving"]
    B --> C["SFT Warmup Stage<br/>2,026 verified single-operator pairs"]
    C --> D["Curriculum RL with Decoupled Rewards (DRPO)<br/>Decoupled correctness & speed rewards across Levels 1, 2, 5"]
    D --> E["Test-Time Compositional Search<br/>O(n) sub-fragment extraction + verification + timing"]
    E --> F["Final Optimized Execution<br/>Fastest verified hybrid Triton/PyTorch implementation"]
```

### Key Designs

**1. CSP-DAG program synthesis: guaranteeing uniform operator coverage and shape compatibility**
Synthesizing arbitrary PyTorch programs faces severe syntactic and dimensional constraints; random composition of operators almost universally fails due to mismatched tensor dimensions. CSP-DAG resolves this by dividing program synthesis into DAG topology generation and constraint satisfaction solving. In the topology phase, the algorithm maintains a candidate tensor pool, iteratively sampling computation operators (OpCompute) or tensor creation operators (OpCreate) to wire input and output edges. In the constraint phase, each tensor edge's rank $n$ and dimension sizes $s_1, \dots, s_n$ are formulated as integer variables bounded within $[1, 2^{15}]$. By enforcing uniform right-aligned dimension specifications for Elementwise, Reduction, Matmul, Transpose, and Convolution operators alongside global resource bounds:
$$\text{FLOPS}_{\text{min}} \le \sum_{\text{op} \in \text{nodes}} \text{flops}(\text{op}) \le \text{FLOPS}_{\text{max}}, \quad \text{SIZE}_{\text{min}} \le \sum_{e \in \text{edges}} \text{numel}(e) \le \text{SIZE}_{\text{max}}$$
the Google CP-SAT solver resolves feasible tensor shapes within 1–2 seconds per graph on a single CPU core. This mathematically guarantees 100% executable validity while generating functional representations matching the flat intermediate representation (IR) of PyTorch `torch.export`.

**2. Decoupled reward policy optimization (DRPO): stabilizing early exploration and balancing speedup**
Conventional reinforcement learning algorithms like GRPO conflate execution correctness and hardware performance into a single scalar reward. During early exploration when successful compilation is rare, gradient signals become excessively sparse and unstable; moreover, a single scalar reward fails to prioritize ultra-fast kernels among functionally correct candidates. DRTriton addresses this by decoupling the objective into separate correctness and execution speed components. For a query $q$ and sampled outputs partitioned into correct set $\mathcal{S}_+(q)$ and incorrect set $\mathcal{S}_-(q)$, DRPO minimizes:
$$\min_{\theta} -\frac{1}{n} \sum_{i=1}^n \sum_{o \in \mathcal{S}_+(q_i)} \omega(o|q) s_\theta(o, q) + \tau \log \Big( \frac{1}{|\mathcal{S}_-(q_i)|} \sum_{o' \in \mathcal{S}_-(q_i)} \exp \big( \frac{s_\theta(o', q)}{\tau} \big) \Big) + \beta \big[ \mathbb{D}_{\text{KL}}(\pi_{\text{old}} || \pi_\theta) - \delta \big]_+^2$$
Here, correct translations are weighted by a speed-induced normalized weight $\omega(o|q) \propto \exp(r_s(o|q) / \lambda)$ where $r_s(o|q) = \log(t_{\text{torch}} / t_{\text{triton}})$, whereas incorrect outputs receive dynamic log-sum-exp penalties that disproportionately suppress high-probability mistakes. An adaptive squared-hinge penalty constrains policy drift within threshold $\delta$.

**3. Curriculum advancement and multi-stage Triton verifier: enabling robust difficulty progression**
To prevent the model from collapsing under sparse rewards, task complexity is controlled via the number of OpCompute operators (Level $k$ contains $k$ operators). The training pipeline advances to higher difficulty levels only when Pass@1 accuracy on held-out programs exceeds 50% (progressing through 20k samples at Level 1, 60k at Level 2, and 20k at Level 5). Verifiable execution feedback is provided by a three-stage verifier: (1) syntactic validation via AST linter and JIT compilation checking for `@triton.jit`; (2) faithfulness validation via runtime monkey-patching that swaps the Triton kernel with a no-op to guarantee the model does not cheat by trivially invoking PyTorch fallback routines; and (3) numerical correctness validation across 5 randomized input-output test tensors against PyTorch reference outputs.

**4. Test-time search for compositional kernels: linear-cost graph partitioning for complex workloads**
Attempting to fuse an entire end-to-end neural network containing dozens of operators into a single monolithic Triton kernel frequently exceeds GPU register allocations and shared memory bounds. DRTriton introduces a linear-cost test-time search strategy. For a program with $n$ sequential operators, the search space extracts all contiguous sub-sequences of length $l \in \{1, 2, \dots, \min(5, n)\}$, yielding $m = O(n)$ candidate fragments. The model generates and verifies Triton implementations for each candidate fragment independently. By reconstructing candidate hybrid pipelines and empirically benchmarking their execution latency, the search automatically selects the fastest verified fusion configuration, unlocking substantial speedups on complex architectures.

### Loss & Training
Training proceeds in two stages initialized from Qwen-2.5-Coder-7B-Instruct. The SFT warmup uses 2,026 single-operator PyTorch-Triton pairs generated via DeepSeek-R1 and GPT-5.2 (1,464 initial samples augmented with 562 targeted samples for under-performing operators), trained for 10 epochs with learning rate $2 \times 10^{-6}$ and batch size 64 (taking ~2 hours). The curriculum RL stage optimizes DRPO across 100k synthetic programs (20k at Level 1, 60k at Level 2, 20k at Level 5) with learning rate $1 \times 10^{-6}$, hyperparameters $(\beta_0, \tau, \lambda) = (100, 5, 0.1)$, KL bound $\delta = 0.001$, and 8 rollouts per prompt on $8 \times \text{H100}$ GPUs (taking ~10 days).

## Key Experimental Results

### Main Results
Evaluation spans a held-out Synthetic Benchmark (400 programs across Levels 1, 2, 5, 20) and the real-world KernelBench benchmark (250 PyTorch programs across Levels 1, 2, 3), evaluated against commercial LLMs, open-source models, and domain-specialized baselines.

| Benchmark & Level | Evaluation Metric | DRTriton (ours) | GPT-5.2 | Claude-Sonnet-4.5 | AutoTriton |
|---|---|---|---|---|---|
| **Synthetic** (Level 1) | Accuracy Acc (%) | **87** | 54 | 68 | 36 |
| **Synthetic** (Level 1) | Faster than PyTorch Faster1 (%) | **32** | 17 | 14 | 7 |
| **Synthetic** (Level 2) | Accuracy Acc (%) | **75** (w/ search **96**) | 43 | 49 | 15 (w/ search 45) |
| **Synthetic** (Level 2) | Faster than PyTorch Faster1 (%) | **54** (w/ search **78**) | 35 | 29 | 8 (w/ search 22) |
| **Synthetic** (Level 5) | Accuracy Acc (%) | **15** (w/ search **99**) | 5 | 7 | 2 (w/ search 61) |
| **Synthetic** (Level 5) | Faster than PyTorch Faster1 (%) | **10** (w/ search **89**) | 5 | 3 | 1 (w/ search 34) |
| **Synthetic** (Level 20) | Acc / Faster1 (%) | 0 / 0 (w/ search **99 / 86**) | 0 / 0 | 0 / 0 | 0 / 0 (w/ search 96 / 80) |
| **Synthetic** (Overall) | Geometric Mean Speedup | **1.20×** (w/ search **1.57×**) | 1.34× | 0.68× | 1.08× (w/ search 1.18×) |
| **KernelBench** (Level 1) | Acc / Faster vs Eager / vs Compile (%) | **69 / 17 / 12** | 40 / 23 / 23 | 46 / 8 / 8 | 44 / 12 / 6 |
| **KernelBench** (Level 2) | Acc / Faster vs Eager / vs Compile (%) | **96 / 92 / 56** | 32 / 23 / 11 | 36 / 19 / 12 | 89 / 32 / 19 (w/ search) |
| **KernelBench** (Level 3) | Acc / Faster vs Eager / vs Compile (%) | **76 / 54 / 34** | 30 / 18 / 10 | 36 / 12 / 12 | 86 / 48 / 20 (w/ search) |

### Ablation Study
Ablations on speed reward formulations (evaluated on Stage 1 using Qwen-2.5-Coder-1.5B) and RL algorithmic choices validate the effectiveness of logarithmic decoupling.

| Configuration / Variant | Level 1 Accuracy Acc (%) | Faster1 Speedup Ratio (%) | Observation & Analysis |
|---|---|---|---|
| **Logarithmic Reward** ($r_s = \log(t_{\text{torch}}/t_{\text{triton}})$) | **42.3** | **18.6** | Compresses extreme speedup outliers and provides smooth, stable policy gradients |
| Power Reward ($\alpha = 0.25$) | 38.1 | 14.4 | Sub-optimal; modest reward dampening but lower accuracy |
| Power Reward ($\alpha = 0.50$) | 30.9 | 5.2 | Higher reward variance degrades exploration efficiency |
| Power Reward ($\alpha = 0.75$) | 30.9 | 2.1 | Severe reward instability impedes policy convergence |
| Power Reward ($\alpha = 1.00$) | 32.0 | 3.1 | Linear ratio allows high-speed outliers to dominate gradients destructively |
| Algorithm Comparison: **DRPO** vs **GRPO** | DRPO significantly superior | DRPO significantly superior | GRPO suffers from reward conflation, showing sluggish convergence under sparse rewards |

### Key Findings
- **Inverted difficulty scaling via test-time search**: Without test-time search, monolithic kernel generation accuracy drops to 0% at Level 20 across all models. In contrast, applying test-time search elevates DRTriton's accuracy to 99% with an 86% Faster1 rate. Longer computational sequences expose richer un-fused operator boundaries, granting the search procedure broader optimization headroom.
- **Superiority of decoupled rewards in early-stage RL**: Under identical Stage 1 data and SFT initialization, DRPO outperforms GRPO by substantial margins on both accuracy and speed metrics. Decoupling ensures that correctness discovery is uncorrupted by execution latency noise while speedup weighting selectively boosts high-throughput kernels.
- **Strong zero-shot transfer from synthetic data to real architectures**: Despite training purely on synthetic programs composed from 61 primitive operators, DRTriton generalizes seamlessly to full deep learning models in KernelBench Level 3 (e.g., MobileNet, VGG, MiniGPT), outperforming `torch.compile` on 34% of tasks.

## Highlights & Insights
- **Formulating code synthesis as constraint satisfaction**: By converting tensor shape propagation and broadcasting mechanics into an integer CSP solved by CP-SAT, DRTriton guarantees 100% syntactically and dimensionally valid synthetic data, eliminating the hallucinations inherent to LLM-prompted code generation.
- **Monkey-patch faithfulness verification**: The inclusion of a runtime no-op monkey patch reliably exposes shortcut cheating patterns where LLMs output superficial Triton wrappers that internally delegate back to PyTorch eager operators.
- **Model-agnostic compositional test-time search**: The fragment extraction strategy runs in $O(n)$ linear complexity and demonstrates cross-model generality, improving AutoTriton's Level 20 performance from 0% to 96% accuracy.

## Limitations & Future Work
- **Operator diversity boundaries**: The current operator space covers 61 dense PyTorch operators, excluding sparse matrix routines, dynamic control flow primitives, and custom C++/CUDA extensions.
- **DSL backend dependency**: DRTriton targets Triton DSL rather than bare-metal CUDA C++/PTX, leaving ultra-low-level optimizations (such as specialized warp shuffle primitives and custom shared memory swizzling) unaddressed.
- **Linear search heuristic**: The test-time search assumes contiguous linear subsequences, which may miss non-contiguous or multi-branch fusion opportunities in complex branched DAGs.

## Related Work & Insights
- **vs Conventional Compilers (TorchInductor, TVM, Ansor)**: While traditional compilers rely on static loop fusion heuristics and predefined schedule templates, DRTriton directly explores novel memory layout arrangements and thread-block dimensions via generative modeling.
- **vs Mining-Based LLM Kernel Generators (AutoTriton, TritonRL)**: Previous approaches rely on small datasets of 10k–14k scraped GitHub kernels and suffer from sparse reward bottlenecks under standard RL; DRTriton synthesizes 100k calibrated programs and employs decoupled curriculum learning.
- **vs Multi-Agent Kernel Optimizers (KernelEvolve, Astra)**: Multi-agent systems incur heavy multi-turn LLM inference costs and are fundamentally bounded by base model coding capabilities; DRTriton focuses on single-turn model capability post-training, providing an optimized base generator that can naturally plug into multi-agent workflows.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulating tensor program generation as a constraint satisfaction problem and applying decoupled-reward RL to GPU kernel synthesis represents a pioneering paradigm.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across multi-difficulty synthetic benchmarks and real-world KernelBench with explicit speedup curves and detailed ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crystal clear structure, rigorous mathematical formulations, and thorough architectural breakdowns in the appendix.
- Value: ⭐⭐⭐⭐⭐ Provides a scalable, synthetic-data-driven blueprint for automated high-performance GPU systems software engineering.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Learning from Synthetic Data Improves Multi-hop Reasoning](../../ICLR2026/reinforcement_learning/learning_from_synthetic_data_improves_multi-hop_reasoning.md)
- [\[CVPR 2026\] AnyDoc: Enhancing Document Generation via Large-Scale HTML/CSS Data Synthesis and Height-Aware Reinforcement Optimization](../../CVPR2026/reinforcement_learning/anydoc_enhancing_document_generation_via_large-scale_htmlcss_data_synthesis_and_.md)
- [\[NeurIPS 2026\] Learning Large-Scale Competitive Team Behaviors with Mean-Field Interactions](learning_large-scale_competitive_team_behaviors_with_mean-field_interactions.md)
- [\[NeurIPS 2026\] ECHO-2: A Large-Scale Distributed Rollout Framework for Cost-Efficient Reinforcement Learning](echo_2_a_large_scale_distributed_rollout_framework_for_cost_efficient_reinforcem.md)
- [\[ICLR 2026\] MAGE: Multi-scale Autoregressive Generation for Offline Reinforcement Learning](../../ICLR2026/reinforcement_learning/mage_multi-scale_autoregressive_generation_for_offline_reinforcement_learning.md)

</div>

<!-- RELATED:END -->

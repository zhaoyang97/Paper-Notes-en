---
title: >-
  [Paper Note] Reasoning with Neural Cellular Automata
description: >-
  [ICLR 2027][Others][Neural Cellular Automata] Demonstrates that strictly local, asynchronous Neural Cellular Automata solve mazes, hard Sudoku, ARC-AGI-1, and raw pixel-space Visual Sudoku with strong OOD generalization via replay-perturbation training and test-time scaling.
tags:
  - ICLR 2027
  - Others
  - Neural Cellular Automata
  - Visual Reasoning
  - Test-Time Scaling
date: 2026-12-19
content_hash: 430a6cc505582893
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/others/reasoning_with_neural_cellular_automata/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/others/reasoning_with_neural_cellular_automata/) for clean math rendering, diagrams, and cross-venue search.

# Reasoning with Neural Cellular Automata

**Conference**: ICLR 2027  
**arXiv**: [2609.36126](https://arxiv.org/abs/2609.36126)  
**OpenReview**: [https://openreview.net/forum?id=WW3DRigdv3](https://openreview.net/forum?id=WW3DRigdv3)  
**Area**: Others  
**Keywords**: Neural Cellular Automata, Visual Reasoning, Test-Time Scaling, Self-Organizing Systems, Adaptive Compute  
**Web**: [https://en.papernotes.org/ICLR2027/others/reasoning_with_neural_cellular_automata/](https://en.papernotes.org/ICLR2027/others/reasoning_with_neural_cellular_automata/)  

## TL;DR
This paper demonstrates that strictly local, asynchronously updated Neural Cellular Automata (NCAs) can solve complex multi-step visual reasoning tasks—including large mazes, extreme Sudoku, ARC-AGI-1, and raw pixel-space Visual Sudoku—while achieving strong out-of-distribution generalization and self-repair through sample replay, stochastic perturbations, and three-axis test-time compute scaling.

## Background & Motivation
Prevailing architectures for visual and symbolic reasoning—ranging from in-context prompted LLMs to compact Recurrent Visual Reasoning (RvR) models such as HRM, TRM, and LoopViT—rely heavily on global all-to-all connectivity and synchronized updates so every token can attend to the entire context at every step. That architectural choice incurs heavy data-movement energy costs and restricts deployment onto decentralized, low-power, or neuromorphic computing substrates. Biological intelligence, by contrast, routinely performs sophisticated computation through local interactions among asynchronous units without a central clock.

Although Neural Cellular Automata (NCAs) have proven remarkably parameter-efficient and fault-tolerant in morphogenesis, pattern regeneration, segmentation, and control, it remained an open question whether strict spatial locality can support complex multi-step logical reasoning. Earlier local approaches either addressed only simple pathfinding or per-task fixed-size subsets of ARC-AGI-1 (such as ARC-NCA, which trained a separate model per task and reached 12.9%), or relaxed strict locality on global constraint satisfaction problems (such as Sheaf-ADMM allowing agents to observe full Sudoku rows, columns, and blocks). The core tension is that multi-step reasoning demands long-range coordination and global consistency, whereas strictly local, asynchronous cells face an inherent spatial communication bottleneck that standard short-horizon synchronous training fails to overcome.

This paper directly tests whether global connectivity and synchronization are necessary for effective reasoning by building a complete NCA architecture, training protocol, and test-time scaling framework for distributed visual reasoning. **Core idea: combine strictly local 3×3 perception (including position-specific fixed attention), sample-replay training regularized with stochastic perturbations, and three-axis test-time scaling (enhanced by Niche-Capped Diversity Pruning and decentralized confidence-based adaptive firing) so compact NCAs self-organize interpretable, OOD-generalizing, and self-repairing reasoning dynamics across space and time.**

## Method

### Overall Architecture
An NCA represents a reasoning problem on a 2D cell grid $X^{(t)} \in \mathbb{R}^{H \times W \times C}$ whose topology mirrors the board. Each cell partitions its channels into functional slices: an immutable input slice $C_{\text{in}}$ encoding static constraints or clues, an output slice $C_{\text{out}}$ for token readout, a hidden slice $C_{\text{hid}}$ for latent computation, and (for multi-task ARC-AGI-1) a mutable task slice $C_{\text{task}}$. At each discrete step, every cell senses only its immediate $3 \times 3$ Moore neighborhood, computes a candidate update through a shared weight-tied module, and applies it residually under an independent stochastic firing mask; after $D$ iterations, predictions and per-cell confidences are decoded directly from $C_{\text{out}}$. Training stabilizes long-horizon attractors via truncated BPTT over a sample replay buffer with stochastic perturbations, while inference scales along space, time, and parallel stochastic trials with diversity-preserving pruning or local adaptive firing.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["2D Grid Input<br/>Orthogonal token embeddings + noise init"] --> B["Local Perception & Fixed Attention<br/>3×3 sensing → shared MLP/SwiGLU → async residual update"]
    B -->|Training rollouts| C["Sample Replay & Stochastic Perturbation<br/>Replay pool + noise/damage/target swap + truncated BPTT"]
    C -.->|Write evolved states back| B
    B -->|Inference rollouts| D["Three-Axis Test-Time Scaling & Niche-Capped Pruning<br/>Space/time/parallel scaling + periodic niche deduplication"]
    B -->|Adaptive inference| E["Decentralized Confidence-Based Adaptive Compute<br/>Confident cells lower fire rate, focusing compute on active fronts"]
    D --> F["Final Grid Solution<br/>Conf@K or Majority-Vote Pass@M"]
    E --> F
```

### Key Designs

**1. Local Perception & Fixed Attention: Efficient routing within a strict 3×3 neighborhood**

Unlike classic NCAs that operate directly on RGB pixels, discrete reasoning tasks must cleanly separate fixed puzzle clues from mutable working memory. The authors map discrete tokens to fixed orthonormal embeddings stored in an immutable input slice $C_{\text{in}}$ (acting as information-blocking walls in mazes, clamped clues overlapping $C_{\text{out}}$ in Sudoku, or a read-only slice in ARC-AGI-1), while leaving $C_{\text{hid}}$ and $C_{\text{out}}$ free for iterative computation. On ARC-AGI-1, a learned global task embedding is injected into $C_{\text{task}}$ at $t=0$ so a single NCA executes different spatial transformation rules depending on the task context.

For neighborhood sensing, Maze and Visual Sudoku use position-independent $3 \times 3$ convolutions (learned for Maze, fixed Sobel and identity filters for Visual Sudoku). On Sudoku and ARC, the authors initially tested local $3 \times 3$ self-attention but discovered that trained query-key attention weights collapsed into static, spatially structured patterns invariant to both cell states and rollout step. Replacing dynamic self-attention with **Fixed Attention** directly parameterizes static position-specific $3 \times 3$ mixing weights $A_{i,j,n}^{(k)}$ alongside value projections:

$$z_{i,j}^{(k)} = \sum_{n=1}^{9} A_{i,j,n}^{(k)} \left(V^{(k)} x_n^{(t)}\right)$$

Eliminating per-step query-key dot products reduces compute while simultaneously accelerating convergence and improving solve rates on both Sudoku-OOD and Sudoku-Extreme. The perceived vector passes through a shared two-layer ReLU MLP (or SwiGLU for ARC) to produce $\Delta x_{i,j}^{(t)}$, applied residually under an asynchronous firing mask $m_{i,j}^{(t)} \sim \operatorname{Bernoulli}(p_{\text{fire}})$. On Sudoku and ARC, cells also apply per-cell group $L_2$ normalization after each update, constraining channel groups to unit spheres to stabilize long oscillatory dynamics.

**2. Sample Replay & Stochastic Perturbation: Regularizing local rules into generalizable attractors**

Unrolling from fresh initializations over a fixed short horizon causes NCAs to memorize fragile, horizon-specific trajectories that diverge on harder or longer test rollouts. To emulate extended dynamics without backpropagating through thousands of steps, the authors maintain a fixed-capacity replay buffer of previously evolved grids, mixing sampled buffer states with a fraction $r_{\text{seed}}$ of fresh initializations, unrolling for $N$ steps, and writing the resulting states back into the pool.

Crucially, training injects three stochastic perturbations: Gaussian state noise added to non-frozen channels during rollout, random circular zeroing masks applied pre-rollout to simulate localized state damage, and target swapping (with probability $p_{\text{swap}}$, replacing a sample's clues and target with another board from the dataset so cells must continuously sense their inputs and re-converge). Ablations confirm that sample replay and these perturbations are decisive for OOD generalization. For ARC-AGI-1, where multi-phase computation is required, the authors add a learned step embedding $e_{\text{step}}^{(t)}$ to $C_{\text{hid}}$ during training and decentralize it at inference into per-cell local clocks that increment only when each cell fires, paired with per-task test-time training (TTT) over 51 offline dihedral and color-permutation augmentations.

**3. Three-Axis Test-Time Scaling & Niche-Capped Pruning: High-efficiency state-space exploration under tight budgets**

Asynchronous updates and Gaussian state initialization make NCA rollouts naturally stochastic, enabling test-time compute to expand along three orthogonal axes: **spatial substrate scaling** (tiling additional cells onto position-independent maze models to solve grids up to $500\times$ larger in area with zero weight updates), **temporal scaling** (increasing rollout depth $D$ so local waves traverse larger boards or backtrack further), and **parallel trials scaling** (launching $K$ independent trajectories and selecting the winner via mean board confidence $\text{Conf@K}$ on Maze/Sudoku or majority voting $\text{Pass@M}$ on ARC). Injecting moderate Gaussian noise during the first 25% of test-time steps further boosts accuracy across benchmarks by helping trajectories escape local constraint minima.

Because naive parallel scaling costs $O(K \times D)$ and many independent trials collapse onto duplicate intermediate boards, the authors introduce **Niche-Capped Diversity Pruning**. Across $m$ equidistant checkpoints along horizon $D$, active trajectories are decoded into discrete board predictions and grouped into equivalence classes ("niches") sharing the exact same board state. Each niche is capped at $n_{\text{cap}} = 3$ highest-confidence seeds, and the surviving pool is halved to $\lfloor K/2 \rfloor$ while prioritizing distinct niches before resuming rollout. Total compute shrinks to:

$$\text{FLOPs}(m) = \frac{2 - 2^{-(m-1)}}{m} \cdot (K \cdot D)$$

This yields exact theoretical FLOP reductions of 25.0% ($m=2$), 53.1% ($m=4$), and 75.1% ($m=8$), freeing budget to explore deeper horizons on diverse candidate hypotheses.

**4. Decentralized Confidence-Based Adaptive Compute: Concentrating updates on unsolved fronts and damage**

Prior adaptive-compute RvR methods rely on global early-exit signals (such as learned halting or global entropy) that switch off the entire grid at once. Exploiting NCA asynchrony, each cell monitors its own readout confidence $c_{i,j}^{(t)} = \max_v \ell_{i,j}(v)$ and independently lowers its firing probability from $p_{\text{fire}} = 0.8$ to $p_{\text{low}} = 0.4$ once $c_{i,j}^{(t)} > \tau_{\text{halt}}$ (0.95). Without any central coordinator or extra parameters, already-resolved path segments go largely dormant while computation concentrates organically on active backtracking fronts and newly damaged regions.

### Loss & Training
Maze, Sudoku, and Visual Sudoku train with MSE loss between $C_{\text{out}}$ and target orthonormal token embeddings (or target MNIST pixel patches), whereas ARC-AGI-1 uses a linear readout head with cross-entropy loss (masking out canvas padding tokens). Truncated BPTT supervision windows $\mathcal{W}$ are tailored to task structure: all-step supervision over the chunk for Maze, Sudoku-OOD, and Visual Sudoku; final-window supervision ($w=16$ out of $N=64$ steps) for ARC-AGI-1; and last-step-only supervision ($|\mathcal{W}|=1$) for Sudoku-Extreme to grant intermediate latent steps maximum freedom for trial-and-error search. All models optimize with AdamW (gradient clipping 1.0, EMA decay 0.999); training requires roughly 3 minutes for Maze-OOD (TPU v5lite), 22 hours for Sudoku-Extreme (TPU7x), 24 hours for ARC-AGI-1 pre-training (TPU7x), and about 3 days on 64 TPU v5p chips for 256×256 Visual Sudoku due to full 1024-step unrolled backpropagation.

## Key Experimental Results

### Main Results
The authors evaluate compact NCAs across six benchmarks spanning pathfinding, distributed constraint satisfaction, few-shot abstraction, and raw pixel-space reasoning against strong global and hybrid RvR baselines (DeepThink, PTRM, AKOrN, TRM, and LoopViT):

| Benchmark & Config | Model | Params | Inference FLOPs | Acc (%) |
|---|---|---|---|---|
| Maze-OOD ($13\times 13, K=1$) | DeepThink ($D=100$) / **NCA ($D=300$)** | 784K / **10K** | 160.5B / **1.5B** | 99.9 / **100.0** |
| Maze-OOD ($59\times 59, K=1$) | DeepThink ($D=1000$) / **NCA ($D=2000$)** | 784K / **10K** | 24.1T / **163.4B** | 97.3 / **100.0** |
| Maze-OOD ($201\times 201, K=1$) | DeepThink ($D=2000$) / **NCA ($D=13000$)** | 784K / **10K** | 521.7T / **11.8T** | 74.0 / **100.0** |
| Maze-Hard ($30\times 30, K=1$) | PTRM ($D=16$, A*) / **NCA ($D=200$, A*/BFS)** | 7M / **41K** | 3.8T / **15.3B** | 83.8 / **86.6 (94.7)** |
| Maze-Hard ($30\times 30$, parallel) | PTRM (mode@100) / **NCA (conf@128, A*/BFS)** | 7M / **41K** | 382.2T / **2.0T** | 86.7 / **89.2 (96.2)** |
| Sudoku-OOD ($9\times 9, K=1$) | AKOrN ($D=128$) / **NCA ($D=256$)** | 3M / **160K** | 23.8B / **11.7B** | 51.7 / **66.1** |
| Sudoku-OOD ($9\times 9$, parallel) | AKOrN (conf@4096) / **NCA (conf@2048)** | 3M / **160K** | 97.3T / **23.9T** | 89.5 / **98.5** |
| Sudoku-Extreme ($9\times 9, K=1$) | PTRM ($D=64$) / **NCA ($D=2048$)** | 5M / **603K** | 1.6T / **371.3B** | **87.3** / 75.6 |
| Sudoku-Extreme ($9\times 9$, parallel) | PTRM (conf@100) / **NCA (conf@512)** | 5M / **603K** | 164.0T / **190.1T** | **98.8** / 92.7 |
| ARC-AGI-1 ($32\times 32$, pass@2) | TRM ($K=1000$) / **NCA ($K=3264$)** / **NCA E ($K=9792$)** | 7M / **3.5M** / **10.5M** | 3.8P / **2.4P** / **7.1P** | 44.6 / **48.8** / **51.3** |
| ARC-AGI-1 ($32\times 32$, pass@2) | LoopViT s / m / l ($K=510$) | 3.8M / 11.3M / 17.6M | 80.1T / 132.7T / 220.5T | 60.1 / 63.8 / **65.8** |
| ARC-AGI-1 ($32\times 32$, pass@64) | **NCA ($K=3264$)** / **NCA E ($K=9792$)** | **3.5M** / **10.5M** | **2.4P** / **7.1P** | **60.3** / **63.0** |
| Visual-Sudoku ($256\times 256, K=1$) | **NCA** (Easy ID $D=1024$ / Hard OOD $D=3072$) | **2.1M** | **283.2T** / **849.5T** | **87.8** / **18.9** |

### Ablation Study
The table below summarizes wall-clock H100 speedups from Niche-Capped Diversity Pruning on Sudoku-Extreme (110,000 test puzzles, $K=512, D=2048$) and compute/recovery gains from decentralized adaptive firing on $201\times 201$ Maze-OOD:

| Experiment & Config | Metric | Note |
|---|---|---|
| Pruning baseline (unpruned, $m=1$) | 18.42 h (1.00×) | End-to-end H100 runtime across 110,000 Sudoku-Extreme boards |
| Niche-Capped Pruning ($m=2$) | 13.82 h (25.0% FLOP cut) | Matches theoretical 1.33× ceiling with minimal accuracy change |
| Niche-Capped Pruning ($m=4$) | 8.66 h (53.1% FLOP cut) | Tracks theoretical 2.13× ceiling closely |
| Niche-Capped Pruning ($m=8$) | **4.63 h (3.98× speedup)** | 75.1% FLOP cut (4.01× ceiling); <0.9% sorting/compaction overhead |
| Iso-compute depth shift ($D_{\text{base}}=64$) | 25.6% → **81.7%** | Reallocating compute to 4× depth ($D=256, m=8$) adds +56.1 pts |
| Adaptive firing ($201\times 201$ normal) | 1.29× steps, **0.71× cell updates** | $p_{\text{fire}}=0.4$ when $c_{i,j}>0.95$ cuts total cell updates by ~29% |
| Adaptive firing ($t=6000$ circular damage) | **0.94× steps, 0.52× cell updates** | Faster recovery and nearly 2× fewer total operations after damage |

### Key Findings
- **The locality bottleneck produces an interpretable "spatial chain-of-thought"**: On the 679 Maze-Hard boards solved by both models, globally connected TRM jumps to the answer in $3.3 \pm 2.3$ prediction steps, whereas the strictly local NCA takes $42.3 \pm 21.1$ steps, unfolding visible wavefront expansion and dead-end pruning reminiscent of slime molds and BFS. On raw-pixel Visual Sudoku, cells spontaneously execute a three-stage pixel-space reasoning trace: canonicalizing unseen MNIST clues into class prototypes, displaying superpositions of candidate digits during search, and converging on crisp rendered solutions.
- **Sample replay, asynchrony, and stochasticity are essential for OOD generalization**: Removing sample replay or training perturbations (noise, damage, target swap) sharply degrades OOD accuracy, and asynchronous updates are particularly vital on Sudoku to break symmetry and escape local constraint minima. Counterintuitively, injecting Gaussian noise at test time improves performance across benchmarks (lifting Sudoku-OOD from 97.0% to 98.5%, Sudoku-Extreme from 91.9% to 92.7%, and Maze-Hard A* from 88.1% to 89.2%).
- **Intermediate-backtrack Sudokus are harder than extreme ones, and ARC is selection-limited**: On Sudoku-Extreme, NCAs struggle most on intermediate tdoku difficulty bins (6–16 backtracks) rather than the highest bins (54–290), suggesting denser local constraint entanglement creates trickier local attractors. On ARC-AGI-1, Pass@64 reaches 60.3% (63.0% for a 3-model ensemble) versus 48.8% Pass@2, showing that stochastic rollouts frequently discover correct programs that majority voting fails to surface.

## Highlights & Insights
- **Empirically motivated Fixed Attention**: Rather than keeping dynamic self-attention by default, the authors inspect learned $3 \times 3$ attention maps, discover that Q-K weights collapse into static spatial couplings, and replace them with directly parameterized fixed weights—simultaneously reducing cost and boosting accuracy. This diagnostic pattern transfers readily to local graph networks and recurrent grid architectures.
- **Trading redundant breadth for deeper exploration**: Niche-Capped Diversity Pruning directly addresses trajectory collapse in stochastic parallel sampling, achieving a 3.98× real wall-clock speedup on H100 GPUs with <0.9% overhead and turning iso-compute reallocation into a +56.1-point gain in low-budget regimes.
- **Fault tolerance and efficiency reinforce each other**: Decentralized confidence-based firing shows that local dormancy not only trims ~29% of cell updates during normal solving, but also cuts both recovery steps (0.94×) and cumulative operations (0.52×) under unseen mid-rollout circular damage, offering a compelling algorithmic blueprint for neuromorphic and spatial hardware.

## Limitations & Future Work
- **Non-local training remains a bottleneck**: While inference is completely decentralized and local, training still relies on global loss aggregation and truncated BPTT—requiring 3 days on 64 TPU v5p chips for 1024-step unrolls on 256×256 Visual Sudoku, with occasional loss spikes. Short-horizon diffusion denoising curricula or local learning rules (such as Equilibrium Propagation or eligibility traces) are promising next steps.
- **Propagation delays on dense global-constraint tasks**: Strict $3 \times 3$ locality inevitably introduces communication latency, leaving single-rollout NCAs behind globally connected models on Sudoku-Extreme (75.6% vs. PTRM 87.3%) and ARC-AGI-1 (48.8% vs. LoopViT-s 60.1%). Augmenting predominantly local NCAs with sparse, low-bandwidth long-range channels is a natural hardware-aware extension.
- **Simple random search and voting at test time**: Parallel test-time exploration currently relies on unguided random restarts, and the >11-point gap between ARC Pass@2 (48.8%) and Pass@64 (60.3%) underscores the weakness of simple majority voting. Active curiosity-driven diversity search and learned local verifiers could unlock substantial gains.

## Related Work & Insights
- **vs DeepThink / TRM / PTRM / LoopViT**: Mainstream RvR models rely on global or hybrid self-attention to solve grids in very few iterations via non-local jumps, at the cost of larger parameter counts and global synchronization. NCAs operate with strictly $3 \times 3$ local connectivity and 10K–3.5M parameters, excelling at extreme spatial length generalization and self-repairing adaptive compute while trading off more local propagation steps.
- **vs AKOrN / Sheaf-ADMM**: AKOrN introduces oscillatory sphere normalization and parallel sampling but retains global connectivity, while Sheaf-ADMM relaxes strict locality on Sudoku by letting agents see full rows, columns, and blocks. This paper preserves strict $3 \times 3$ locality everywhere yet surpasses AKOrN on Sudoku-OOD (98.5% vs. 89.5%) with ~18× fewer parameters and 4× fewer FLOPs.
- **vs Earlier Pathfinding NCAs & ARC-NCA**: Prior NCA reasoning efforts (Earle et al., 2023; Etienne et al., 2025) were limited to narrow pathfinding or training one separate NCA per ARC task (12.9% accuracy). Through task-embedding conditioning, Fixed Attention, replay-perturbation regularization, and three-axis test-time scaling, this work elevates a single NCA to multi-task ARC-AGI-1 (48.8%–51.3% Pass@2), Sudoku-Extreme, and 256×256 pixel-space reasoning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decisively challenges the assumption that complex multi-step reasoning requires global connectivity, introducing Fixed Attention, Niche-Capped Diversity Pruning, and decentralized adaptive compute.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates six diverse visual, symbolic, and raw-pixel benchmarks with aligned FLOP accounting, component ablations, damage-recovery tests, and real H100 wall-clock speedups.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative structure, compelling qualitative visualizations (wavefront backtracking, Sudoku local-minimum escape, pixel-space CoT), and thorough architectural and hyperparameter appendices.
- Value: ⭐⭐⭐⭐⭐ Establishes a highly parameter-efficient local paradigm for recurrent visual reasoning and charts a practical path toward neuromorphic and decentralized low-power AI hardware.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] Discrete Neural Algorithmic Reasoning](../../ICML2025/others/discrete_neural_algorithmic_reasoning.md)
- [\[ACL 2025\] Implicit Reasoning in Transformers is Reasoning through Shortcuts](../../ACL2025/others/implicit_reasoning_in_transformers_is_reasoning_through_shortcuts.md)
- [\[AAAI 2026\] Regular Games – an Automata-Based General Game Playing Language](../../AAAI2026/others/regular_games_--_an_automata-based_general_game_playing_language.md)
- [\[ICLR 2026\] Neural Force Field: Few-shot Learning of Generalized Physical Reasoning](../../ICLR2026/others/neural_force_field_few-shot_learning_of_generalized_physical_reasoning.md)
- [\[ICLR 2027\] Not Every Correction Helps: Gain-Guided Continual Test-Time Adaptation](not_every_correction_helps_gain-guided_continual_test-time_adaptation.md)

</div>

<!-- RELATED:END -->

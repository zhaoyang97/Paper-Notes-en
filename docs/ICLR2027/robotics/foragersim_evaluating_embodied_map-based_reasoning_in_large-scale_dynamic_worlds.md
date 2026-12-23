---
title: >-
  [Paper Note] ForagerSim: Evaluating Embodied Map-Based Reasoning in Large-Scale Dynamic Worlds
description: >-
  [ICLR 2027][Robotics & Embodied AI][Embodied Navigation] An open-source Unity simulation platform decoupling perception, scale, topology, dynamics, and task complexity to benchmark map-based reasoning across RL, ROS 2 autonomy stacks, and humans.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Embodied Navigation
  - Cognitive Maps
  - Reinforcement Learning
date: 2026-12-19
content_hash: 373dce666e6c8d03
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/foragersim_evaluating_embodied_map-based_reasoning_in_large-scale_dynamic_worlds/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/foragersim_evaluating_embodied_map-based_reasoning_in_large-scale_dynamic_worlds/) for clean math rendering, diagrams, and cross-venue search.

# ForagerSim: Evaluating Embodied Map-Based Reasoning in Large-Scale Dynamic Worlds

**Conference**: ICLR 2027  
**arXiv**: [2610.26395](https://arxiv.org/abs/2610.26395)  
**OpenReview**: [https://openreview.net/forum?id=KH9izZNOKI](https://openreview.net/forum?id=KH9izZNOKI)  
**Code**: [https://github.com/MrTomzor/foragersim](https://github.com/MrTomzor/foragersim)  
**Area**: Robotics & Embodied AI  
**Keywords**: Embodied Navigation, Cognitive Maps, Simulation Benchmark, Reinforcement Learning, Autonomous Exploration  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/foragersim_evaluating_embodied_map-based_reasoning_in_large-scale_dynamic_worlds/](https://en.papernotes.org/ICLR2027/robotics/foragersim_evaluating_embodied_map-based_reasoning_in_large-scale_dynamic_worlds/)  

## TL;DR
This paper introduces ForagerSim, an open-source Unity-based simulation platform that independently varies scale, topology, dynamics, sensing, and task complexity to benchmark RL agents, a classical ROS 2 exploration stack, and a human reference across 8 scenarios, exposing map-based reasoning as the primary bottleneck for learned policies in complex topologies and homing-based foraging.

## Background & Motivation
Animals foraging across vast, constantly changing habitats do not act purely reactively; they construct scalable cognitive maps that support efficient planning, homing, and adaptation to environmental shifts—bats navigate over tens of kilometers, and search-and-rescue dogs learn to traverse rubble systematically through reinforcement alone. Current embodied AI systems split into two incomplete paradigms. Hand-engineered mobile robotics autonomy stacks combine hierarchical metric and topological mapping to explore kilometer-scale unknown spaces, yet they break whenever unmodeled dynamics such as smoke, movable debris, moving pedestrians, or sensor faults appear. Conversely, end-to-end reinforcement learning (RL) policies can adapt to arbitrary dynamics, but rarely develop reusable map-like spatial memory, while large language models remain brittle over long-horizon embodied spatial tasks.

Progress toward architectures that learn map-based reasoning end to end has been stalled because the three relevant research communities evaluate agents under incompatible assumptions. Robotics simulators such as Habitat, ProcTHOR, and Explore-Bench are confined to single static indoor buildings, whereas large-scale outdoor simulators like AirSim, UnrealZoo, and MetaUrban incur heavy rendering overhead (e.g., 83 FPS for UnrealZoo on an RTX 4090) that prohibits multi-million-step RL training. Long-horizon RL memory benchmarks such as MemoryMaze, MemoryGym, POPGym, and Craftax are restricted to abstract grid-worlds or small layouts where memoryless wall-following or random walks often suffice. Animal-inspired suites like Animal-AI and Avalon either operate inside small arenas or use open topologies that do not stress large-scale mapping.

To bridge robotics, reinforcement learning, and cognitive science, the authors design a shared testbed that separates perceptual complexity from spatial mapping difficulty while enabling direct, apples-to-apples evaluation of learned policies, engineered stacks, and humans. **Core idea: build ForagerSim as a modular, chunk-streamed Unity simulator offering both a 3,000+ steps/s 2D Semantic Depth Sensor abstraction and full 3D RGB/LiDAR modes, unified across Gymnasium and ROS 2 interfaces to expose map-based reasoning failures on multi-object search and well-alternation foraging.**

## Method

### Overall Architecture
ForagerSim implements its procedural world generation, physics, dynamics, and sensing from scratch in C# inside Unity, communicating over a lightweight Python TCP connector that exposes identical scenarios through Gymnasium, ROS 2, and a human-playable UI. Every benchmark world is specified by three JSON configuration files (world, agent, and task), while an interface-agnostic tracker computes rewards and termination so RL policies, classical robotics stacks, and humans are scored under identical seeds and physics.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Three JSON Configs<br/>World / Agent / Task"] --> B["Modular Streaming World Generation<br/>Dependency Graph + Chunk Loading"]
    B --> C["2D Semantic Depth & 3D Sensing<br/>Fast 2DSDS Rays / RGB-LiDAR"]
    C --> D["Unified Lockstep Interface<br/>Python TCP Adapter"]
    D -->|Gym / ROS 2 / Human UI| E["Actuation & World Dynamics<br/>Rubble / Smoke / Walkers"]
    E --> F["Unified Reward & Well-Alternation Task<br/>Coverage + Pickups / Homing Cycle"]
    F -->|Next Step| B
```

### Key Designs

**1. Modular Streaming World Generation: decouple difficulty axes at kilometer to infinite scale**

Most embodied simulators couple scene geometry with task logic and load entire arenas into memory, causing step cost to grow with map size. ForagerSim decomposes procedural generation into modular Generator components that declare required and provided data layers, automatically resolving execution order via a dependency graph. Borrowing chunk streaming from Minecraft, worlds are generated and loaded on demand within an agent's active radius and unloaded once left behind. Hierarchical oriented "structures" (such as cities or mazes) instantiate finer substructures (houses, rooms) as the agent approaches, enabling constant per-step simulation cost even across tens of kilometers or unbounded worlds like infinite forests and the Hula Valley bat-foraging scene.

Each scenario is governed by separate world, agent, and task JSON files, with topology, dynamics, and task generation deriving independent deterministic seeds. Researchers can vary scale, bottleneck topology, dynamic hazards, or reward distributions with a few config edits, or expose a single scalar difficulty parameter that smoothly interpolates corridor length and submaze room count for curriculum learning.

**2. 2D Semantic Depth & 3D Sensing: isolate spatial reasoning from high-dimensional vision**

Training long-horizon RL directly from photorealistic RGB frames conflates visual representation learning with spatial memory and makes large-scale experiments prohibitively slow. Although ForagerSim's underlying environments are fully 3D—supporting RGB/RGB-D cameras, 2D/3D LiDAR, GPS, compass, and noisy IMU/odometry—the default evaluation mode introduces the 2D Semantic Depth Sensor (2DSDS). It casts $N$ horizontal rays ($N=19$ with a 30 m maximum range in experiments) and returns an $N \times (D+1)$ tensor containing each ray's normalized depth and a $D$-dimensional one-hot semantic class vector (obstacles, reward objects, movable rubble, smoke, walkers, or wells).

This abstraction remains groundable on real robots by pairing depth sensors with modern segmentation models, yet allows headless CPU-only simulation to exceed 3,000 steps per second on a standard laptop. The agent is a 1-unit-diameter sphere controlled via discretized velocity commands (3 linear and 5 angular velocity bins) that can physically push movable debris, while optional fault models inject smoke-induced false LiDAR hits, lens occlusion, odometry drift, or actuator failures.

**3. Unified Reward & Well-Alternation Task: force cognitive mapping through uncued homing**

In unordered multi-object search, even large indoor mazes can often be cleared by reactive wall-following or random walks, making them weak tests of true map-based reasoning. ForagerSim keeps a single reward scheme across all tasks—$+50$ per collected reward object, $-0.1$ per collision, and $+0.01$ per newly observed square meter tracked on a ground-truth 2D occupancy grid to bootstrap sparse exploration—and adds a foraging task adapted from hippocampal rat experiments.

In the well-alternation task, visually identical "wells" (sharing one semantic class) are placed throughout the world, with the agent starting next to a designated home well. Exactly one well is primed at a time without visual indication from afar; standing within 3 m of the primed well for 10 consecutive steps spawns 3 reward objects nearby, and collecting all three arms the next well, alternating indefinitely between a uniformly sampled random well and the home well. Crucially, an 8-sector ($45^\circ$ per bin) egocentric cue indicates direction and distance to the active random well, but all cue channels drop to zero when returning to the home well—and absolute pose observations are removed—forcing the agent to rely on spatial memory of landmarks and topology rather than reactive roaming.

**4. Unified Lockstep Interface: enable fair head-to-head comparison across communities**

To put learned agents, ROS 2 navigation stacks, and human players on equal footing, ForagerSim runs in strict lockstep driven by the Python TCP connector: Unity advances physics by one step only upon receiving an action message, then returns all published sensor topics. Thin adapters translate these ROS-inspired topic messages into Gymnasium step calls, native ROS 2 topics/services, or a human-control visualization displaying 2DSDS depth, semantics, and compass readings for WASD/Space play. Because the independent reward tracker and lockstep synchronization apply identically to every interface—including the ROS 2 planner—all baselines share the same sensing, step budget, and scoring rules, while multiple headless Unity processes run on separate ports for parallel RL rollouts.

### Loss & Training
Rather than introducing a new algorithm, the paper establishes standardized training and evaluation baselines across four agent types:
- **PPO (memoryless model-free baseline)**: Stable-Baselines3 v2.7.1 defaults (`MultiInputPolicy` concatenating flattened observations into separate $2 \times 64$ tanh MLP actor and critic networks), with no frame stacking or recurrence, trained on CPU (16 threads).
- **DreamerV3 (learned-memory model-based baseline)**: Official JAX `size12m` preset (RSSM deterministic state 2048, hidden size 256, 16 classes, 256 MLP units) using only MLP encoder/decoder branches for vector 2DSDS observations; batch size 8, sequence length 48, replay context 16, replay buffer $10^6$ steps, `float32` compute on A100 GPUs.
- **Training & evaluation protocol**: 4 parallel simulator instances and 3 training seeds per RL method, with training budgets scaled to convergence per scenario (1.5M steps on `memorymaze15x15` up to 60M steps on `forest-foraging`) and episode lengths of 1,000–5,000 steps; fully trained seeds are evaluated on 5 unseen procedurally generated worlds.
- **ROS 2 Frontier Explorer (engineered baseline)**: Maintains a 0.5 m resolution 2D occupancy grid from 2DSDS rays and pose (excluding reward objects as obstacles), clusters frontiers of at least 5 cells, picks the nearest frontier via Dijkstra flood-fill, plans A* paths with 0.4 m obstacle inflation, and tracks waypoints via carrot-on-a-stick control; switches to direct pickup whenever a reward object is spotted and resumes exploration upon collection or after 10 unseen steps.
- **Adaptive curriculum & memory variants**: On `4arm-submazes-foraging`, a scalar difficulty in $[0, 1]$ scales central arm length and submaze room count; collecting $\ge 8$ objects in an episode (random well $\to$ home well $\to$ next random well) raises global difficulty by $+0.025$, otherwise lowers it by $-0.025$. Three DreamerV3 memory variants are tested under this curriculum: `bl256` (256-step sequence length), `consec4` (4 chained 48-step windows carrying recurrent state), and `TBTT` (sequential replay carrying state across episodes with replay context 0).

## Key Experimental Results

### Main Results
The table below reports mean per-episode return and standard deviation across 8 scenarios (5 unseen evaluation worlds averaged over 3 training seeds). Frontier-Explorer is omitted from foraging tasks because pose observations are disabled there and would require re-engineering SLAM and task-specific behavior logic.

| World (Steps / Scale / Objects) | Difficulty Axis | PPO | DreamerV3 | Frontier-Explorer | Human |
|---|---|---|---|---|---|
| `memorymaze15x15` (1000 / 75×75m / 6) | Static simple topology | $309 \pm 39$ | $320 \pm 26$ | $\mathbf{339} \pm 1$ | $\mathbf{339} \pm 1$ |
| `10houses-fenced` (4000 / 298×220m / 60) | Static large bottlenecks | $366 \pm 303$ | $2292 \pm 481$ | $1947 \pm 389$ | $\mathbf{3452} \pm 134$ |
| `4arm-submazes` (5000 / 200×200m / 36) | Static complex topology | $504 \pm 210$ | $777 \pm 160$ | $1868 \pm 44$ | $\mathbf{1895} \pm 3$ |
| `5houses-dynamic` (2000 / 130×130m / 20) | Simple dynamics (movable rubble) | $377 \pm 282$ | $984 \pm 120$ | $152 \pm 0$ | $\mathbf{1114} \pm 100$ |
| `5houses-sar` (2000 / 130×130m / 20) | Hard dynamics (heavy rubble + smoke + walkers) | $142 \pm 45$ | $864 \pm 196$ | $118 \pm 49$ | $\mathbf{957} \pm 99$ |
| `ratmaze-foraging` (2000 / 42×42m / $\infty$) | Bounded small foraging | $470 \pm 525$ | $2883 \pm 256$ | – | $\mathbf{3827} \pm 515$ |
| `forest-foraging` (4000 / 130×130m+inf / $\infty$) | Unbounded open foraging | $335 \pm 269$ | $1619 \pm 1370$ | – | $\mathbf{4220} \pm 639$ |
| `4arm-submazes-foraging` (2000 / 200×200m / $\infty$) | Complex topology foraging | $94 \pm 79$ | $272 \pm 131$ | – | $\mathbf{1133} \pm 119$ |

### Ablation Study
The upper half breaks down collected objects (OBJ) and explored area (Coverage, in $10^2\,\text{m}^2$) to isolate how topology, dynamics, and task structure affect each paradigm; the lower half reports the converged difficulty ceiling (0–1 scale) of DreamerV3 memory variants under the adaptive curriculum on `4arm-submazes-foraging`.

| Analysis Axis / Config | Metric | Result | Note |
|---|---|---|---|
| `4arm-submazes`: DreamerV3 vs Frontier | OBJ / Coverage | $14.9 \pm 3.1$ / $43.3 \pm 8.9$ vs $35.4 \pm 0.9$ / $98.5 \pm 1.5$ | RL repeatedly loops inside submazes; explicit mapping covers nearly the entire maze |
| `10houses-fenced`: DreamerV3 vs Frontier vs Human | OBJ / Coverage | $37.9 \pm 8.4$ / $401.0$ vs $30.2 \pm 8.5$ / $436.9$ vs $58.8 \pm 2.7$ / $512.6$ | Rewards spawn only indoors; uniform frontier coverage trails semantic prioritization |
| `5houses-sar`: DreamerV3 vs Frontier | OBJ / Coverage | $14.8 \pm 3.7$ / $135.0$ vs $0.0 \pm 0.0$ / $118.0$ | Static-map assumption fails on rubble and smoke; Frontier collects zero objects |
| `4arm-submazes-foraging`: DreamerV3 vs Human | OBJ / Coverage | $4.5 \pm 2.5$ / $49.2 \pm 19.5$ vs $21.6 \pm 2.5$ / $55.3 \pm 5.7$ | Without pose input, RL fails to home reliably while human completes 3+ cycles |
| Curriculum + DreamerV3 `baseline` | Converged difficulty (0–1) | ~0.4–0.6 | Plateaus at intermediate scale; never solves full 1.0 difficulty |
| Curriculum + DreamerV3 `bl256` | Converged difficulty (0–1) | ~0.4–0.6 | Extending BPTT window from 48 to 256 matches baseline speed without higher ceiling |
| Curriculum + DreamerV3 `consec4` | Converged difficulty (0–1) | ~0.4–0.6 | Chaining four 48-step chunks converges slower and still stalls at 0.4–0.6 |
| Curriculum + DreamerV3 `TBTT` | Converged difficulty (0–1) | ~0.4–0.6 | MemoryMaze-style sequential TBTT is slowest and fails to reach full difficulty |

### Key Findings
- **Topological complexity—not raw scale—breaks current RL policies**: On unordered `memorymaze15x15`, memoryless PPO reaches $309 \pm 39$ against the $339 \pm 1$ optimum, proving that well-connected indoor mazes do not require mapping. Once bottlenecked dead-end submazes are introduced in `4arm-submazes`, PPO (504) and DreamerV3 (777) collapse relative to Frontier-Explorer (1868) and the human player (1895).
- **Learned policies and classical autonomy stacks exhibit complementary failure modes**: Blocking house entrances with pushable rubble and adding smoke and chaotic walkers (`5houses-dynamic`, `5houses-sar`) completely defeats Frontier-Explorer ($0.0$ objects collected), whereas DreamerV3 learns to push through rubble and reaches near-human scores (984 vs 1114; 864 vs 957). Conversely, in `10houses-fenced`, rewards lie exclusively inside houses, so DreamerV3 exploits this semantic bias to beat Frontier-Explorer's uniform coverage (2292 vs 1947).
- **Pose-free well-alternation is a sharp litmus test for cognitive maps**: When relative-to-spawn coordinates were initially provided, DreamerV3 exploited a trivial shortcut ("navigate to $(0,0)$ whenever the cue vanishes"). Removing pose exposes the gap: DreamerV3 still achieves ~75% of human score in the small, well-connected `ratmaze-foraging` (2883 vs 3827) via frequent revisiting, but degrades severely with high variance in unbounded `forest-foraging` ($1619 \pm 1370$ vs 4220, with PPO wandering off into the infinite forest in every world) and collapses on `4arm-submazes-foraging` (272 vs 1133).
- **Curriculum learning and longer recurrent horizons do not fix the representation bottleneck**: Smoothly scaling maze complexity and applying `bl256`, `consec4`, or `TBTT` all plateau between 0.4 and 0.6 difficulty, indicating that standard recurrent latent states struggle to form scalable map-like representations regardless of optimization curriculum or BPTT length.

## Highlights & Insights
- **Decoupling vision from spatial reasoning via 2DSDS**: Rather than paying massive GPU rendering costs upfront, compressing 3D worlds into 19-ray semantic depth observations achieves 3,000+ CPU steps/s while keeping the exact same worlds ready for 3D RGB/LiDAR transfer once spatial architectures mature.
- **A single lockstep substrate bridging Gymnasium and ROS 2**: Decoupling the Unity engine through a Python TCP wrapper and independent reward tracker allows classical ROS 2 planners, RL policies, and human players to compete under identical seeds and dynamics, cleanly mapping each paradigm's blind spots.
- **Exposing evaluation shortcuts in spatial memory benchmarks**: Demonstrating both that memoryless PPO nearly solves unordered MemoryMaze-15×15 and that relative coordinates turn well-alternation into a reactive return-to-origin reflex offers concrete design guidance for future embodied memory benchmarks.

## Limitations & Future Work
- **Quantitative evaluation is limited to 2DSDS and classical RL/ROS baselines**: Although realistic 3D search-and-rescue suburbs and the Hula Valley environment are built into the simulator, all benchmark numbers use the 19-ray 2D abstraction, and the suite has not yet evaluated Transformer memory architectures, explicit differentiable neural maps/SLAM, or VLM/LLM-guided agents.
- **Single-participant human reference and unbenchmarked platform capabilities**: Human upper bounds come from one volunteer, limiting statistical generality; similarly, multi-agent coordination, severe sensorimotor faults, and multi-kilometer streaming worlds are supported by the simulator but remain unquantified in the initial benchmark suite.
- **Promising next steps**: Evaluating end-to-end learnable map architectures (e.g., neural topological/metric memory) on combined hard-topology plus hard-dynamics foraging worlds, and progressively migrating successful 2DSDS policies to ForagerSim's 3D RGB/LiDAR scenes for sim-to-real validation.

## Related Work & Insights
- **vs Habitat / ProcTHOR / Explore-Bench**: Mainstream embodied and exploration suites emphasize photorealistic static single-building interiors; ForagerSim trades upfront visual fidelity for chunk-streamed outdoor scale, search-and-rescue dynamics (rubble, smoke, walkers), and 3,000+ steps/s CPU throughput in 2DSDS mode.
- **vs MemoryMaze / MemoryGym / POPGym**: Existing RL memory benchmarks operate in small mazes or discrete grid-worlds where reactive wall-following often succeeds; ForagerSim reproduces MemoryMaze in continuous physics and shows that combining bottlenecked topologies with pose-free homing provides a far stronger test of map-based reasoning.
- **vs AirSim / UnrealZoo / MetaUrban**: Photorealistic outdoor robotics simulators offer rich multi-sensor urban scenes but run too slowly for large-scale RL (e.g., 83 FPS for UnrealZoo); ForagerSim provides a fast 2D semantic-depth stepping stone on the same underlying 3D worlds.
- **vs Animal-AI / Avalon**: Prior animal-inspired environments are constrained to 40×40 arenas or visually open islands lacking multi-room bottlenecks; ForagerSim brings hippocampal well-alternation and large-scale bat-inspired foraging into modular continuous worlds alongside a ROS 2 autonomy reference.

## Rating
- Novelty: ⭐⭐⭐⭐ Unifies robotics search-and-rescue dynamics, cognitive-map animal paradigms, and Minecraft-style streaming into a fast dual-interface platform targeting learnable map-based reasoning.
- Experimental Thoroughness: ⭐⭐⭐⭐ Systematically isolates topology, dynamics, task structure, and curriculum/memory variants across 8 worlds, though adding neural-map/VLM baselines and 3D evaluations would strengthen coverage.
- Writing Quality: ⭐⭐⭐⭐ Clear motivation, transparent reporting of coordinate shortcuts and AI-assisted engineering, and thorough appendices covering scenario specs and hyperparameters.
- Value: ⭐⭐⭐⭐⭐ Provides a high-throughput, open-source cross-disciplinary testbed that directly enables future work on end-to-end learnable mapping and planning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Beyond the Remembered World: Predictive 4D Belief for Persistent Navigation in Evolving Worlds](beyond_the_remembered_world_predictive_4d_belief_for_persistent_navigation_in_ev.md)
- [\[ICLR 2027\] Commanding Humanoid by Free-form Language: A Large Language-Action Model with Unified Motion Vocabulary](commanding_humanoid_by_free-form_language_a_large_language-action_model_with_uni.md)
- [\[ICLR 2026\] ExoPredicator: Learning Abstract Models of Dynamic Worlds for Robot Planning](../../ICLR2026/robotics/exopredicator_learning_abstract_models_of_dynamic_worlds_for_robot_planning.md)
- [\[ICLR 2027\] The Low-Rank Structure of VLA Reinforcement Learning](the_low-rank_structure_of_vla_reinforcement_learning.md)
- [\[ICLR 2027\] Dex-One2Many: Learning Dexterous Manipulation from a Single Human Demonstration](dex-one2many_learning_dexterous_manipulation_from_a_single_human_demonstration.md)

</div>

<!-- RELATED:END -->

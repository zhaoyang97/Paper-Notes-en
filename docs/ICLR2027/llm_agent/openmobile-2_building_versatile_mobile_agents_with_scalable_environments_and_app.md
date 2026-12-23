---
title: >-
  [Paper Note] OpenMobile-2: Building Versatile Mobile Agents with Scalable Environments and App-Native Tools
description: >-
  [ICLR 2027][LLM Agent][Mobile Agents] OpenMobile-2 scales controllable commercial mobile simulation to 110+ apps with 300+ app-native tools, releasing 11.6K trajectories and 2,475 verifiable RL tasks to reach 79.9 on AndroidWorld and 59.6 on real-device SPA-Bench.
tags:
  - ICLR 2027
  - LLM Agent
  - Mobile Agents
  - Environment Scaling
  - Hybrid GUI and Tool Use
date: 2026-12-19
content_hash: 66759dbf4d5020ce
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/openmobile-2_building_versatile_mobile_agents_with_scalable_environments_and_app/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/openmobile-2_building_versatile_mobile_agents_with_scalable_environments_and_app/) for clean math rendering, diagrams, and cross-venue search.

# OpenMobile-2: Building Versatile Mobile Agents with Scalable Environments and App-Native Tools

**Conference**: ICLR 2027  
**arXiv**: [2610.14157](https://arxiv.org/abs/2610.14157)  
**OpenReview**: [https://openreview.net/forum?id=y9sRfrKe7T](https://openreview.net/forum?id=y9sRfrKe7T)  
**Area**: LLM Agent  
**Keywords**: Mobile Agents, Environment Scaling, Commercial App Simulation, Hybrid GUI and App-Native Tools, Verifiable Reinforcement Learning  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/openmobile-2_building_versatile_mobile_agents_with_scalable_environments_and_app/](https://en.papernotes.org/ICLR2027/llm_agent/openmobile-2_building_versatile_mobile_agents_with_scalable_environments_and_app/)  

## TL;DR
OpenMobile-2 introduces MobileGym++, a controllable 110+ app playground combining 35 replicated commercial apps with Android emulator apps, releases 11.6K SFT trajectories and 2,475 verifiable RL tasks, and unifies GUI actions with app-native tool calls over shared state—reaching 79.9 on AndroidWorld, 50.4 on MobileWorld, and lifting real-device SPA-Bench performance from 31.9 to 59.6.

## Background & Motivation
Mobile agents built on vision-language models (VLMs) depend heavily on large-scale interaction experience across diverse applications and tasks. While frontier closed-weight systems rely on proprietary trajectories, open-source efforts largely depend on a narrow set of open-source apps and system utilities inside Android emulators (e.g., AndroidWorld, OpenMobile) or static human-recorded datasets (e.g., AITW, GUI-Odyssey). Running real commercial apps such as Taobao or Ctrip on physical devices or emulators introduces login friction, irreversible side effects, costly resets, and poor parallelization for reinforcement learning (RL). Conversely, existing simulated environments (such as early MobileGym and AppWorld) support clean resets but cover too few commercial domains with shallow workflows and lack a scalable construction recipe.

Two core tensions hold back open mobile agents. First, realistic commercial workflows are long-horizon, cross-app, and grounded in persistent business state (orders, carts, budgets, itineraries), yet emulators cannot replicate these states cheaply or deterministically at RL scale. Second, GUI-only interaction is universal but slow and brittle, whereas existing hybrid approaches mostly attach external MCP servers or system-level shortcuts rather than letting applications expose their own native structured interfaces over the same underlying state.

OpenMobile-2 tackles these bottlenecks jointly across environments, data synthesis, and action interfaces by scaling specification-driven commercial app simulation alongside Android emulators and exposing scoped app-native tools on top of shared application stores. **Core idea: scale controllable commercial mobile simulation (MobileGym++) with emulator apps into a 110+ app playground, synthesize large-scale SFT trajectories and verifiable RL tasks (OpenMobile-Data-v2), and unify GUI actions with app-native tool calls over shared persistent state.**

## Method

### Overall Architecture
OpenMobile-2 is a full open-source mobile agent stack spanning controllable environments, automated data synthesis, hybrid GUI-tool interfaces, and two-stage SFT + RL training. It pairs 35 newly built high-fidelity commercial simulator clients (63 simulated clients in total) with 62 Android emulator apps to form a 110+ app playground, generates executable instructions and filtered teacher trajectories from state-action transition graphs, optimizes policies via Hybrid SFT and DAPO RL with programmatic state-diff rewards, and evaluates both GUI-only and hybrid modes on MobileGym++ Bench alongside established emulator and real-device benchmarks.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["110+ App Playground<br/>63 simulator clients + 62 emulator apps"] --> B["MobileGym++ Commercial Simulation<br/>Spec-driven replication + cross-app flows"]
    B --> C["Shared-State Hybrid GUI & Native Tools<br/>300+ foreground-scoped tools sharing app store"]
    C --> D["OpenMobile-Data-v2 Pipeline<br/>Transition graphs -> task synthesis -> teacher rollouts"]
    D -->|11.6K trajectories| E["Two-Stage Training<br/>Hybrid SFT + DAPO RL"]
    D -->|2K+ verifiable tasks| E
    E --> F["MobileGym++ Bench & Multi-Suite Eval<br/>Controlled GUI vs. Hybrid + real-device transfer"]
```

### Key Designs

**1. MobileGym++ Commercial Simulation: Specification-driven high-fidelity app replication and cross-app workflows**

To overcome the shallow coverage of prior simulators, MobileGym++ extends the browser-hosted MobileGym runtime with 35 newly replicated commercial-style applications across seven domains—shopping, travel, finance, social, productivity, entertainment, and lifestyle (e.g., Taobao, JD, Ctrip, DiDi, Meituan, RedNote)—bringing the simulator inventory to 63 clients (47 commercial-style and 16 system apps). Agents observe raw screen pixels only, with no accessibility tree or direct backend access, while the entire device state is serializable for deterministic reset and lightweight parallel execution.

Rather than mocking static screens, each replica begins with a formal behavior specification defining its data schema, page nodes, UI elements, action IDs, expected business-state writes (e.g., adding an SKU to a cart), and state checks. Human annotators iteratively refine visual and functional fidelity against the live counterpart, and every client must pass two pre-delivery gates: a coverage check verifying that every declared interaction binds to an implementation, and a core-flow replay confirming that each transition produces the declared state change. Across the 35 new apps, medians reach 37 routes, 166 interactive actions, 86 page transitions, and an interaction depth of 3 from the home screen—representing 1.48x more actions and 1.91x more transitions than the 12 retained MobileGym business apps. Explicit cross-app primitives (clipboard transfer, app-to-app sharing, payment redirection, and media selection) allow persistent business objects to flow across app boundaries on a shared resettable device.

**2. Shared-State Hybrid GUI & Native Tools: Interleaving structured calls and screen actions seamlessly**

Pure GUI interaction requires lengthy, error-prone navigation on commercial workflows, while prior hybrid setups mostly bolt on external tools disconnected from internal app state. MobileGym++ exposes over 300 carefully scoped app-native tools across more than 50 applications (including system clients like Clock and Notes), covering structured read operations (e.g., item search, summaries) and state-changing writes (e.g., adding to cart, creating alarms).

Every tool follows a semantic-equivalence and shared-state principle: tool handlers and GUI components read and write the exact same persistent store (such as `useTaobaoStore`), so both channels produce identical state transitions and are judged by the same terminal checker. At each step, app-native tools occupy the same single-action slot as `mobile_use` GUI actions. Crucially, an application's tool catalog is dynamically appended only while that application is in the foreground and removed when it leaves the foreground, preventing prompt bloat while allowing agents to interleave GUI clicks and native tool calls freely within a single task.

**3. OpenMobile-Data-v2 Pipeline: Transition-graph task synthesis and verified rollout collection**

To scale diverse interaction experience without costly human annotation, OpenMobile-Data-v2 builds a state-action transition graph for every application, where nodes are representative UI states and edges are state-changing actions. For Android emulator apps, automated exploration discovers screens and merges perceptually similar screenshots; for MobileGym++, the same global view (overall functionality and entry points) and local view (immediately reachable states) are derived directly from each app's backend specification. Conditioned on these views, Gemini-3.1-Pro-Preview synthesizes realistic user-goal instructions without naming specific widgets, tools, or verifier fields, followed by quality and deduplication filtering.

Gemini-3.1-Pro-Preview then acts as a teacher agent, outputting a `Thought:` paragraph and one action per turn. Rollouts are retained only when they pass runtime-specific verification—a vision-language judge on the Android emulator and programmatic state checkers on MobileGym++—and undergo step-level filtering to strip redundant loops and no-op actions. This yields 11,643 SFT trajectories (118,582 steps: 7,725 emulator and 3,918 simulator, including 1,774 hybrid GUI-tool trajectories) plus 2,475 executable RL task triples (instruction, initial state snapshot, programmatic verifier). Domain coverage is well balanced (overall Gini coefficient 0.43; simulator subset 0.25), task goals have a low mean pairwise cosine similarity of 0.43, and 30% of trajectories span multiple apps.

**4. MobileGym++ Bench: Business-state verification and controlled GUI vs. Hybrid evaluation**

Existing benchmarks often rely on device-level artifacts or model judges that fail to verify nuanced commercial outcomes. MobileGym++ Bench comprises 215 long-horizon tasks across seven business domains—109 single-app, 74 two-app, 27 three-app, and 5 four-app tasks (106 cross-app in total). Each task binds a fixed initial state and grades success purely through a programmatic before/after diff over application business objects, without inspecting screenshots or invoking an LLM judge. Because every task remains solvable via GUI-only actions, GUI-only and Hybrid agents are evaluated under identical tasks, initial states, and terminal checkers.

### A Worked Example
Consider MobileGym++ Bench Task 111 (hybrid shopping): purchase a Jianmu large-capacity 316 stainless steel insulated flask on Taobao, select the saved address labeled "School", and pay using Huabei installments.

1. **Dynamic foreground tool mounting**: Once the agent opens Taobao, the environment appends Taobao's native tool catalog alongside `mobile_use`.
2. **Structured lookup and cart mutation**: The agent invokes `taobao__search_items` to find candidate flasks, calls `taobao__get_item_summary` to verify the 316 stainless steel specification, and calls `taobao__add_to_cart` to write the matching SKU directly into the shared `useTaobaoStore`, bypassing multi-page browsing and SKU modals.
3. **Handoff back to GUI for checkout**: The agent calls `taobao__prepare_checkout`, which deliberately opens the confirmation screen as a non-persisted draft without creating an order or payment. The agent then switches to GUI actions to select the "School" address and complete Huabei installment payment.
4. **Programmatic business-state verification**: The checker inspects the final business store to confirm a newly paid order matching the target item, address label, and payment method.

### Loss & Training
OpenMobile-2 fine-tunes Qwen3.5-9B and Qwen3.6-27B backbones in two stages with the vision tower frozen throughout:

- **Supervised Fine-Tuning (SFT)**: Trained for 5 epochs in Megatron-SWIFT with learning rate $5 \times 10^{-6}$ (cosine schedule), native $1080 \times 2400$ screenshots, and a normalized $999 \times 999$ coordinate space, keeping only the 3 most recent screenshots in context (older frames collapsed to placeholder text). Two runs are trained per backbone: GUI-only SFT (9,869 trajectories / 106,488 steps) and Hybrid SFT (all 11,643 trajectories / 118,582 steps with tool-aware prompts).
- **Reinforcement Learning (RL)**: Initialized from Hybrid SFT and trained in `verl` on 512 sampled executable MobileGym++ tasks for 150 steps (group size 8, rank-64 LoRA, learning rate $1 \times 10^{-6}$) using GRPO-style group-relative advantages and the DAPO objective (asymmetric clipping $\epsilon_{\text{low}}=0.2$, $\epsilon_{\text{high}}=0.28$, KL coefficient 0.01). Unlike SFT, RL retains full episode screenshot history (short side resized to 448 px, up to 32 images, 30-step cap). The episode reward is:

$$r = v \cdot m_{\text{tool}} \cdot \ell - 0.2\, n_{\text{fmt}} - 0.2\, f_{\text{succ}}$$

where $v \in \{0,1\}$ is a relaxed state verifier (goal satisfied with only benign extra state changes; reported benchmark accuracy uses the strict verifier), $m_{\text{tool}}=2$ if the rollout invokes at least one app-native tool and $1$ otherwise, $\ell$ is a length factor equal to $1$ up to 12,000 tokens and linearly decaying to $0.5$ at 28,672 tokens, $n_{\text{fmt}}$ counts malformed turns, and $f_{\text{succ}}=1$ penalizes false completion claims.

## Key Experimental Results

### Main Results
Performance across five benchmarks spanning emulator apps, simulated commercial apps, and physical Android devices (`*` denotes results reproduced by the authors):

| Method | AndroidWorld Pass@1 | AndroidWorld Pass@3 | MobileWorld GUI | MobileWorld MCP | MobileGym SR / PR | MobileGym++ GUI | MobileGym++ Hybrid | SPA-Bench L3 |
|---|---|---|---|---|---|---|---|---|
| GPT-5.6-Sol (Closed) | – | – | 70.1 | – | – | – | – | 68.1* |
| Gemini-3.1-pro-preview (Closed) | 70.7 | – | 58.1 | – | – | – | – | 70.2* |
| MAI-UI-235B-A22B (Closed) | 76.7 | – | 39.7 | 37.5 | – | – | – | – |
| UI-Venus-1.5-8B (Open-Weight) | 73.7 | – | – | – | 15.4 / 28.3 | 19.5* | 16.3* | 29.8* |
| GUI-Owl-1.5-32B (Open-Weight) | 69.4 | – | 43.9 | 42.5 | 18.4* / 30.9* | 18.6* | 23.3* | – |
| OpenMobile-1-8B (Open-Data) | 64.7 | 78.0 | 17.7 | – | 13.7* / 25.5* | 13.5* | 7.0* | – |
| OpenMobile-2-9B Base (Qwen3.5-9B) | 54.3* | 69.8* | 12.8* | 12.5* | 9.4* / 20.0* | 9.3* | 12.1* | 25.5* |
| OpenMobile-2-9B GUI-only SFT | 72.8 | 81.9 | 38.5 | 12.5 | 34.8 / 51.6 | 40.9 | 41.9 | – |
| OpenMobile-2-9B Hybrid SFT | 73.3 | 83.6 | 39.3 | 27.5 | 35.9 / 52.2 | 39.1 | 44.7 | 48.9 |
| OpenMobile-2-9B + RL | 74.0 | 83.6 | 38.5 | 27.5 | 38.3 / 52.0 | 40.5 | 46.5 | 48.9 |
| OpenMobile-2-27B Base (Qwen3.6-27B) | 67.1* | 81.9* | 35.9* | 32.5* | 37.1* / 50.1* | 46.5* | 50.7* | 31.9* |
| OpenMobile-2-27B GUI-only SFT | 80.8 | 89.7 | 50.4 | 35.0 | 46.9 / 63.1 | 54.9 | 57.7 | – |
| OpenMobile-2-27B Hybrid SFT | 80.8 | 90.5 | 48.7 | 45.0 | 48.4 / 64.5 | 55.3 | 65.6 | 57.4 |
| OpenMobile-2-27B + RL | 79.9 | 90.5 | 50.4 | 42.5 | 51.2 / 66.6 | 57.2 | 67.0 | 59.6 |

### Ablation Study
App-native tool usage statistics on MobileGym++ Bench (215 tasks), where TR is average tool calls per task, #Tools is distinct tools invoked, and #Tasks is tasks with at least one tool call:

| Model | Stage | TR | #Tools | #Tasks (/215) | Note |
|---|---|---|---|---|---|
| GUI-Owl-1.5-8B | – | 0.58 | 15 | 20 | Sparse tool use; Hybrid drops vs. GUI-only (19.5 -> 16.3) |
| GUI-Owl-1.5-32B | – | 0.51 | 51 | 45 | Limited tool adoption with modest gains |
| Qwen3.5-9B | Base | 0.64 | 28 | 21 | Invokes tools on only 21 tasks (+2.8 Hybrid gain) |
| Qwen3.5-9B | + Hybrid SFT | 1.41 | 110 | 113 | Hybrid gain doubles to +5.6; trajectories 4.8 steps shorter |
| Qwen3.6-27B | Base | 1.64 | 97 | 102 | Moderate zero-shot tool use (+4.2 Hybrid gain) |
| Qwen3.6-27B | + Hybrid SFT | 2.23 | 115 | 128 | Hybrid gain rises to +10.3; trajectories 5.8 steps shorter |

Environment-coverage scaling under a fixed 2,000-trajectory emulator budget while holding 15 in-distribution (InD) apps fixed and expanding total training apps from 15 to 53:

| # Train Apps | InD Data Share | Held-out (OOD) Pass@1 | InD Pass@1 |
|---|---|---|---|
| 15 | 100.0% | 60.7 | 73.7 |
| 53 | 39.1% | 67.5 (+6.8) | 71.4 (-2.3) |

### Key Findings
- **Broad gains and strong real-device transfer**: Fine-tuning on OpenMobile-Data-v2 yields large improvements at both scales (+19.7 for 9B and +12.8 for 27B on AndroidWorld) and nearly doubles physical-device SPA-Bench L3 accuracy (27B: 31.9 to 59.6; 9B: 25.5 to 48.9), confirming that simulated and emulator experience transfers to real smartphones.
- **Hybrid training unlocks generalizable tool use**: Exposing app-native tools alone yields weak or even negative gains without training. Adding just 1,774 hybrid trajectories boosts MobileGym++ Hybrid by +5.6 (9B) and +10.3 (27B) while cutting episode length by 4.8–5.8 steps, and transfers to unseen MobileWorld MCP tools (9B: 12.5 to 27.5; 27B: 35.0 to 45.0) without hurting GUI-only performance.
- **RL gains track environment alignment**: DAPO RL on 512 MobileGym++ tasks further improves aligned simulation benchmarks (27B MobileGym SR 48.4 to 51.2, MobileGym++ Hybrid 65.6 to 67.0) and real-device SPA-Bench (57.4 to 59.6), whereas AndroidWorld (80.8 to 79.9) and MobileWorld MCP (45.0 to 42.5) see flat or slightly fluctuating scores.
- **App diversity beats narrow repetition, with minimal benchmark overlap**: Expanding training apps from 15 to 53 at a fixed 2K budget lifts OOD Pass@1 by +6.8 with only a -2.3 InD trade-off. An embedding audit with `text-embedding-3-large` confirms that only 0.39%–2.25% of SFT goals exceed 0.7 cosine similarity with any benchmark and none exceeds 0.9.

## Highlights & Insights
- **Specification-first commercial app simulation**: Defining page graphs, action bindings, and state-change contracts prior to UI implementation—and gating delivery with coverage checks and flow replays—turns app simulation from ad-hoc mockups into a scalable, auditable data factory transferable to web and desktop domains.
- **Semantic-equivalence tools over shared app stores**: Binding app-native tools to the exact same store as the GUI and mounting catalogs dynamically per foreground app enables clean division of labor (e.g., `taobao__prepare_checkout` accelerates search and cart setup while handing final payment confirmation back to the GUI).
- **High leverage from small hybrid mixtures**: Mixing only 1,774 hybrid trajectories into 11.6K demonstrations substantially improves zero-shot tool use on unseen MobileWorld MCP servers, showing that deciding when to invoke structured tools versus GUI controls is a transferable meta-skill.

## Limitations & Future Work
- **Limited cross-runtime RL transfer**: RL is currently run only on 512 MobileGym++ tasks (with a $2\times$ tool-call reward multiplier), yielding clear simulator and SPA-Bench gains but slight regressions on AndroidWorld Pass@1 and MobileWorld MCP relative to Hybrid SFT; mixed-runtime RL or process-level rewards are natural next steps.
- **Manual refinement cost and real-world long tail**: Even with behavior specifications, replicating 35 commercial apps still requires iterative human polishing, and browser-hosted clients do not capture live popups, anti-bot verification, network jitter, or real-time recommendation feeds.
- **Single teacher model and real-world tool governance**: Instruction synthesis and rollout collection rely solely on Gemini-3.1-Pro-Preview, and real mobile ecosystems still lack standardized permission boundaries and confirmation safeguards for app-native write tools.

## Related Work & Insights
- **vs MobileGym (Wu et al., 2026a)**: MobileGym established the resettable browser-hosted simulator but covered only 12 business apps with limited cross-app support; OpenMobile-2 adds 35 deeper commercial replicas (1.48x actions, 1.91x transitions), explicit cross-app flows, and 300+ app-native tools.
- **vs OpenMobile-1 (Cheng et al., 2026)**: OpenMobile-1 introduced transition-graph task and trajectory synthesis primarily on open-source emulator apps; OpenMobile-2 extends this pipeline to large-scale commercial simulation, verifiable RL tasks, and hybrid tool data, raising AndroidWorld Pass@1 from 64.7 (8B) to 74.0 (9B) and 79.9 (27B).
- **vs MobileWorld (Kong et al., 2026) / AppWorld (Trivedi et al., 2024)**: AppWorld is API-only without a mobile GUI, while MobileWorld attaches external MCP servers to a GUI agent; OpenMobile-2 exposes app-native tools directly over shared GUI state, enabling controlled GUI-only versus hybrid evaluation on identical tasks and checkers.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Practical, well-engineered paradigm combining specification-driven commercial app simulation with shared-state app-native tools.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across five runtimes including physical devices, backed by overlap audits, coverage scaling, and tool-efficiency ablations.
- Writing Quality: ⭐⭐⭐⭐☆ Clear organization and thorough appendices (app inventories, spec schemas, hyperparameters, and task examples), though a few figure numbers require cross-checking with text.
- Value: ⭐⭐⭐⭐⭐ High-impact open infrastructure releasing a 110+ app playground, 11.6K trajectories, 2.4K+ verifiable RL tasks, and a 215-task dual-mode benchmark.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Pack Light, CarryOn: Building Object-Oriented Context for Long-Horizon Agents](pack_light_carryon_building_object-oriented_context_for_long-horizon_agents.md)
- [\[ICLR 2027\] CAVEAT: Towards Robust Computer-Use Agents in Incentive-Misaligned Environments](caveat_towards_robust_computer-use_agents_in_incentive-misaligned_environments.md)
- [\[ICLR 2027\] Schema: Discovering Unknown Environments via Agentic Program Induction](schema_discovering_unknown_environments_via_agentic_program_induction.md)
- [\[AAAI 2027\] Benchmarking Living-Screen-Native GUI Agents on Short-Video Platforms](../../AAAI2027/llm_agent/benchmarking_living-screen-native_gui_agents_on_short-video_platforms.md)
- [\[ICLR 2026\] ViMo: A Generative Visual GUI World Model for App Agents](../../ICLR2026/llm_agent/vimo_a_generative_visual_gui_world_model_for_app_agents.md)

</div>

<!-- RELATED:END -->

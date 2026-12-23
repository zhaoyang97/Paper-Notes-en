---
title: >-
  [Paper Note] Can LLM Agents Respond to Disasters? Benchmarking Heterogeneous Geospatial Reasoning in Emergency Operations
distinctions: [Oral]
description: >-
  [NeurIPS 2026][LLM Agent][disaster response] Introduces DORA, the first agentic benchmark for end-to-end operational disaster response, comprising 515 expert-designed tasks across 45 real-world disaster events and a 108-tool MCP library, revealing severe compositional fragility and domain grounding bottlenecks in 13 frontier LLMs.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "disaster response"
  - "LLM agents"
  - "geospatial reasoning"
  - "remote sensing"
  - "benchmark"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/can_llm_agents_respond_to_disasters_benchmarking_heterogeneous_geospatial_reason/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/can_llm_agents_respond_to_disasters_benchmarking_heterogeneous_geospatial_reason/) for clean math rendering, diagrams, and cross-venue search.

# Can LLM Agents Respond to Disasters? Benchmarking Heterogeneous Geospatial Reasoning in Emergency Operations

**Conference**: NeurIPS 2026  
**arXiv**: [2605.11633](https://arxiv.org/abs/2605.11633)  
**Code**: [https://github.com/Junjue-Wang/DORA](https://github.com/Junjue-Wang/DORA)  
**Area**: LLM Agent  
**Keywords**: disaster response, LLM agents, geospatial reasoning, remote sensing, benchmark  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/can_llm_agents_respond_to_disasters_benchmarking_heterogeneous_geospatial_reason/](https://en.papernotes.org/NeurIPS2026/llm_agent/can_llm_agents_respond_to_disasters_benchmarking_heterogeneous_geospatial_reason/)  

## TL;DR
Introduces DORA, the first agentic benchmark for end-to-end operational disaster response, comprising 515 expert-designed tasks across 45 real-world disaster events and a 108-tool MCP library, revealing severe compositional fragility and domain grounding bottlenecks in 13 frontier LLMs.

## Background & Motivation
Natural disasters and humanitarian emergencies—such as earthquakes, hurricanes, floods, wildfires, and landslides—cause tens of thousands of casualties and hundreds of billions of dollars in infrastructure losses every year. Operational disaster response requires far more than passive visual interpretation of isolated satellite frames; it demands compound, multi-faceted analytical workflows. Responders must interpret heterogeneous multi-sensor imagery under challenging atmospheric conditions, reason over road networks and critical infrastructure layers, formulate evacuation routes and logistics under strict physical capacity constraints, monitor the dynamic evolution of hazard fronts across multi-temporal sequences, and compile actionable situation reports.

However, existing evaluation ecosystems suffer from a critical disconnect. General-purpose agent benchmarks (such as WebArena, SWE-bench, and GAIA) focus predominantly on web navigation, desktop automation, or software engineering in synthetic digital environments, bypassing the continuous spatiotemporal semantics and sensor noise of the physical world. Conversely, remote sensing and earth observation benchmarks (such as xBD, DisasterM3, Earth-Agent, and ThinkGeo) remain largely confined to atomic perception, bi-temporal change detection, or single-step visual question answering. They isolate perception models from downstream GIS operations, logistics planning, and operational decision-making, leaving the full operational emergency response pipeline essentially unbenchmarked.

The key insight of this paper is to bridge remote sensing perception and real-world emergency management by conceptualizing disaster response as an end-to-end, multi-stage reasoning and execution loop. **Core idea: construct DORA, the first agentic benchmark for end-to-end disaster operational response, grounded in 45 real-world disaster events across 10 hazard types, equipped with a 108-tool MCP library spanning six functional categories, and featuring 515 expert-authored tasks with replayable gold trajectories across five progressive cognitive dimensions to benchmark and diagnose frontier LLM agents.**

## Method

### Overall Architecture
DORA formalizes each disaster operational response task as a tuple $(\mathcal{Q}, \mathcal{D}, \mathcal{T}^*, \mathcal{A}^*)$. Here, $\mathcal{Q}$ represents the natural-language query specifying an operational requirement; $\mathcal{D}$ denotes a heterogeneous data manifest that bundles multi-sensor remote sensing rasters (optical, SAR, and multi-spectral imagery ranging from 0.015 m to 10 m GSD across single-, bi-, and 3–5 phase multi-temporal sequences, paired with elevation and slope layers) alongside social geospatial vector layers (road networks, POIs, facility footprints, population grids); $\mathcal{T}^* = \langle t_1, \dots, t_K \rangle$ designates the expert-verified gold tool-call sequence; and $\mathcal{A}^*$ is a structured ground-truth decision object covering seven canonical types (scalar, string, point, line, polygon, set, dict).

During evaluation, an agent observes solely $(\mathcal{Q}, \mathcal{D})$ and must autonomously compose the correct tool pipeline from a 108-tool MCP library via JSON-RPC, infer proper arguments, and process intermediate outputs. A dual-level protocol systematically evaluates both the tool-execution trajectory and final answer correctness against four atomic scoring operators.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Disaster Operational Input<br/>Operational Query Q + Data Manifest D"] --> D1["Five-Dimension Cognitive Taxonomy<br/>T1 Perception / T2 Spatial / T3 Planning / T4 Temporal / T5 Synthesis"]
    D1 --> D2["108-Tool MCP Geospatial Ecosystem<br/>Perception / Raster / Vector / Logic / Visualization / Summarization"]
    D2 --> D3["Expert Symbolic Trajectories & Fill-the-Blank Replay<br/>GT-mask lookup & deterministic execution engine"]
    D3 --> D4["Dual-Level Evaluation & Diagnostic Protocol<br/>Trajectory metrics + 4 atomic scoring operators + failure attribution"]
    D4 --> Out["Decision-Ready Output A<br/>Evacuation route / logistics allocation / multi-modal report"]
```

### Key Designs

**1. Five-Dimension Cognitive Taxonomy: Hierarchical operational capability staging**
Operational emergency demands vary widely in reasoning depth, making unstratified evaluation incapable of diagnosing specific failure modes. Aligned with international disaster response frameworks (UNOSAT, Copernicus EMS, FEMA ICS, UN OCHA), DORA establishes five progressive task dimensions:
- **T1 Disaster Perception & Assessment (PA)**: Atomic geospatial quantification from single- or bi-temporal imagery (e.g., segmenting damage grades, calculating flooded areas, estimating debris volume), with an average trajectory length of 3.35 steps;
- **T2 Spatial Relational Analysis (SR)**: Multi-layer spatial exposure analysis combining perception masks with vector GIS layers via spatial semantics such as proximity buffering (`vec.buffer`), topological containment, and intersection (`vec.intersect`);
- **T3 Disaster Operational Planning (OP)**: Translating geospatial detections into concrete resource allocation, clearance schedules, vehicle trip planning (`logi.truck_trips`), and shortest accessible evacuation routing under network damage constraints;
- **T4 Temporal Evolution Reasoning (TE)**: Tracking hazard dynamics across 3–5 observation phases (flood progression, fire spread, reconstruction monitoring) via iterative sub-pipelines and cross-phase aggregation to detect peaks and phase transitions;
- **T5 Multi-modal Report Synthesis (RS)**: End-to-end full-stack integration chaining T1–T4 outputs with visualization and narrative summarization tools to render standard situation reports, yielding the longest trajectories averaging 11.96 steps.

**2. 108-Tool MCP Geospatial Ecosystem: Standardized decoupling across six functional categories**
Disaster operations demand tight coordination across specialized vision models, spatial database engines, and planning routines. DORA establishes an extensible Model Context Protocol (MCP) tool library of 108 tools communicating via uniform JSON-RPC interfaces:
- **Perception (31 tools)**: Segmenting building damage, flooded roads, landslides, vehicles, and lava flows using DinoV3, SegFormer, HRNet, and SwinUperNet architectures. All perception models are strictly trained on public splits and evaluated on held-out test distributions to prevent data contamination;
- **Raster (18 tools)**: Implemented on GDAL and Rasterio for pixel-level calculations, including zonal statistics, raster difference (`ras.diff`), area quantification (`ras.area`), and mask polygonization (`ras.vectorize`);
- **Vector (31 tools)**: Built with Shapely, NetworkX, and GeoPandas, handling topological intersections, buffering, network graph pathfinding (`vec.shortest_path`), and POI damage filtering;
- **Logical (15 tools)**: Providing execution control primitives for cross-temporal loops (`logi.loop`), reduction operations (`logi.reduce`), and vehicle capacity calculations;
- **Visualization & Summarization (13 tools)**: Generating multi-panel thematic damage maps (`vis.damage_map`), route overlays (`vis.route_map`), and evidence extraction (`m.extract_evidence`) to format standard situation briefings.

**3. Expert Symbolic Trajectories & Fill-the-Blank Replay: Deterministic grounding decoupled from execution noise**
To overcome the instability and error cascades of live tool execution during dataset curation, DORA adopts a template-based authoring pipeline. Remote sensing and disaster response experts author natural language queries $\mathcal{Q}$ and ground-truth tool sequences $\mathcal{T}^*$. Dynamic intermediate dependencies are encoded as symbolic variable references (e.g., `<mask_path> from trajectory[2].obs`). During gold answer construction, a deterministic replay engine executes the pipeline, substituting perception calls with human-annotated ground-truth masks while executing all downstream analytical, geometric, and logical tools normally. This eliminates perceptual variance during ground-truth answer generation while maintaining fully executable, deterministic trajectories.

**4. Dual-Level Evaluation & Diagnostic Protocol: Multi-faceted trajectory and answer verification**
To decouple procedural reasoning from final decision validity, DORA employs a dual-level scoring regimen:
- **Trajectory Metrics**: Assessing tool invocation structure through Tool-Any-Order (set recall), Tool-In-Order (longest common subsequence), Tool-Exact-Match (longest common prefix), and Parameter Accuracy (argument matching conditioned on correct tool identification);
- **Final Answer Metrics**: Projecting all seven structured output types into four atomic scoring operators:
    - Scalar relative error tolerance:
    $$|y_p - y_g| \leq \tau_r |y_g| \quad (\tau_r = 0.2)$$
    - Normalized string exact match:
    $$\mathrm{nrm}(y_p) = \mathrm{nrm}(y_g)$$
    - Point Euclidean distance threshold:
    $$\|(y_p^x, y_p^y) - (y_g^x, y_g^y)\|_2 \leq \tau_{\text{px}} \quad (\tau_{\text{px}} = 20\text{ px})$$
    - Polygon intersection-over-union gate:
    $$\mathrm{IoU}(y_p, y_g) \geq \tau_{\text{IoU}} \quad (\tau_{\text{IoU}} = 0.5)$$
  Composite types (dicts, sets, lines) inherit these operators via recursive decomposition. Execution efficiency is penalized for redundant steps:
  $$\textsc{Eff} = \frac{|\mathcal{T}^*|}{\max(|\mathcal{T}^{\text{pred}}|, |\mathcal{T}^*|)}$$

## Key Experimental Results

### Main Results
Thirteen frontier commercial and open-source models were benchmarked alongside tool-free vision baselines and the gold trajectory oracle. Final answer accuracy across dimensions, trajectory metrics, and efficiency are summarized below:

| Category | Model | AVG (%) | T1 (PA) | T2 (SR) | T3 (OP) | T4 (TE) | T5 (RS) | T-Exact-M (%) | ParAcc (%) | Eff. (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| Baselines (Tool-free) | Gemini-3.0-Flash (Tool-free) | 18.55 | 5.98 | 19.91 | 17.48 | 29.36 | 20.03 | - | - | - |
| Baselines (Tool-free) | Qwen3-VL-235B (Tool-free) | 18.30 | 5.53 | 28.63 | 12.63 | 27.75 | 16.95 | - | - | - |
| Oracle Reference | Gold Trajectory | 80.48 | 71.31 | 63.19 | 83.63 | 90.77 | 93.50 | 100.0 | 100.0 | 100.0 |
| Commercial Models | Gemini-3.0-Flash | **53.74** | 54.19 | 49.00 | 59.82 | 60.40 | 45.31 | 35.55 | 42.63 | 83.05 |
| Commercial Models | Grok-4.1-Fast | 52.10 | 53.07 | 53.40 | 54.23 | 55.28 | 44.52 | 28.09 | 31.96 | 86.83 |
| Commercial Models | Claude-Sonnet-4.6 | 52.01 | 54.43 | 48.23 | 51.82 | 60.05 | 45.53 | 32.28 | 39.48 | 75.32 |
| Commercial Models | GPT-5.4 | 47.63 | 52.85 | 50.80 | 53.50 | 51.90 | 29.11 | 31.82 | 37.71 | 88.46 |
| Commercial Models | GPT-5.4-Nano | 38.14 | 44.40 | 33.41 | 39.98 | 45.55 | 27.37 | 21.81 | 27.02 | 84.36 |
| Open-Source Models | Qwen3.5-397B-A17B | 53.45 | 51.03 | 53.40 | 51.82 | 61.83 | 49.17 | 32.13 | 36.50 | 76.54 |
| Open-Source Models | MiMo-V2-Pro | 52.89 | 53.68 | 47.43 | 55.48 | 63.58 | 44.26 | 34.24 | 38.45 | 79.11 |
| Open-Source Models | Gemma-4-31B | 51.17 | 51.46 | 49.00 | 52.33 | 61.03 | 42.03 | 32.82 | 38.23 | 86.43 |
| Open-Source Models | MiniMax-M2.7 | 48.35 | 51.87 | 48.53 | 50.16 | 50.59 | 40.62 | 25.32 | 29.68 | 79.33 |
| Open-Source Models | DeepSeek-V3.2 | 48.23 | 49.80 | 49.15 | 50.57 | 50.62 | 41.01 | 30.39 | 34.69 | 72.44 |
| Open-Source Models | Step-3.5-Flash | 46.68 | 49.70 | 44.91 | 48.33 | 48.90 | 41.58 | 25.33 | 29.43 | 78.29 |
| Open-Source Models | GPT-OSS-120B | 35.11 | 42.70 | 37.58 | 42.00 | 24.43 | 28.84 | 22.79 | 26.24 | **90.42** |
| Open-Source Models | Qwen3.5-35B-A3B | 24.01 | 14.15 | 13.89 | 33.08 | 37.62 | 21.30 | 23.10 | 27.08 | 80.39 |

### Ablation Study
To isolate whether the primary performance bottleneck lies in tool selection versus argument grounding, the authors compare Auto-Planning (AP) against Instruction-Following (IF, where oracle tool sequences are provided as hints, leaving argument inference and observation interpretation to the agent):

| Model | Evaluation Protocol | T-Any-O (%) | T-In-Ord (%) | T-Exact-M (%) | ParAcc (%) | Final Answer AVG (%) |
|---|---|---|---|---|---|---|
| Gemini-3.0-Flash | w. AP (Auto-Planning) | 75.17 | 66.57 | 35.55 | 42.63 | 53.74 |
| Gemini-3.0-Flash | w. IF (Instruction-Following) | 82.56 | 82.03 | 62.53 | 53.49 | 55.71 |
| *Protocol Delta* | $\Delta_{\text{AP}\to\text{IF}}$ | *+7.39* | *+15.46* | *+26.98* | *+10.86* | *+1.97* |
| Gemma-4-31B | w. AP (Auto-Planning) | 69.89 | 62.58 | 32.82 | 38.23 | 51.17 |
| Gemma-4-31B | w. IF (Instruction-Following) | 79.80 | 79.63 | 61.76 | 50.24 | 52.25 |
| *Protocol Delta* | $\Delta_{\text{AP}\to\text{IF}}$ | *+9.91* | *+17.05* | *+28.94* | *+12.01* | *+1.08* |
| MiniMax-M2.7 | w. AP (Auto-Planning) | 62.89 | 55.19 | 25.32 | 29.68 | 48.35 |
| MiniMax-M2.7 | w. IF (Instruction-Following) | 80.85 | 79.83 | 50.95 | 43.98 | 52.75 |
| *Protocol Delta* | $\Delta_{\text{AP}\to\text{IF}}$ | *+17.96* | *+24.64* | *+25.63* | *+14.30* | *+4.40* |

Ablating agent execution scaffolding on Gemma-4-31B reveals:
- **ReAct**: AVG 51.17%, T-Exact-M 32.82%, ParAcc 38.23%, Latency 80s/task;
- **Plan-then-Execute (PE)**: AVG 54.41% (+3.24%), T-Exact-M 38.83%, ParAcc 47.27%, Latency 179s/task (upfront decomposition prevents distraction from intermediate masks);
- **Reflexion**: AVG 52.74% (+1.57%), T-Exact-M 36.21%, ParAcc 40.05%, Latency 167s/task (iterative verbal self-correction provides negligible gain for domain parameter grounding);
- **ReWOO**: AVG 44.26% (-6.91%), T-Exact-M 25.18%, ParAcc 25.92%, Latency 82s/task (decoupling execution from intermediate visual/spatial feedback causes severe failure).

### Key Findings
- **Compositional fragility scales steeply with trajectory length**: On short pipelines (2–3 steps), top models track the gold trajectory ceiling within 7%; however, at $\geq 11$ steps (such as T5 tasks), the gap expands to 56%. Because gold trajectory performance remains high on long tasks (93.50%), this divergence stems from compound operational fragility rather than intrinsic task difficulty.
- **The double bottleneck of tool selection and argument grounding**: Under the IF protocol, providing gold tool-order hints dramatically boosts structural prefix matching (T-Exact-M +25% to +29%), yet final answer accuracy improves by only 1.08% to 4.40%. Even with oracle tool ordering, agents remain crippled by incorrect damage category indices, mis-specified resolution scales, and invalid mask references.
- **Three persistent disaster-specific failure modes**:
  1. Disaster-pipeline composition (56.3% of failures): 38.5% link downstream analysis to the wrong upstream raster mask, and 12.8% omit vital spatial operations such as `vec.intersect` or `vec.buffer`;
  2. Damage-semantic grounding (20.3% of failures): Models struggle to map fuzzy natural language descriptions ("destroyed", "flooded") to categorical indices, frequently propagating outdated multi-class index lists after binarization;
  3. Sensor-modality mismatch (14.8% of failures): Conflating raster and vector representations or erroneously invoking optical tools during cloud-occluded or nighttime SAR events.
- **Cross-modality degradation**: Pure optical perception yields 52%–59% accuracy, but adding OSM vector layers degrades accuracy to 18%–27%, and optical-SAR fusion drops it to 24%–36%, highlighting agents' weakness in cross-sensor alignment and symbolic-raster fusion.

## Highlights & Insights
- **First closed-loop operational emergency benchmark**: Shifts the paradigm from isolated remote sensing model benchmarking to end-to-end emergency operational reasoning, connecting sensor perception, spatial relational GIS, logistics constraints, and multi-modal briefing generation.
- **Replayable symbolic trajectory formulation**: Introducing `<var> from trajectory[i]` symbolic variable references combined with deterministic GT-mask replay eliminates perceptual noise while providing fully executable ground-truth traces.
- **Debunking the "planning-only" fallacy**: Demonstrates empirically through IF ablations that tool selection alone is insufficient; domain grounding, parameter binding, and spatial state tracking are the true critical bottlenecks.

## Limitations & Future Work
- **Static snapshot formulation**: Benchmark tasks operate over static multi-temporal slices rather than interactive, dynamic disaster simulators incorporating real-time weather progression and unfolding hazard fronts.
- **Offline decoupled GT masks**: Using ground-truth segmentation masks for gold trajectory derivation isolates planning evaluation from upstream perception noise, but real-world deployments must handle imperfect, noisy model predictions.
- **Future Directions**: Developing specialized disaster-domain instruction tuning (SFT) and reinforcement learning (RL) focused on coordinate reference systems (CRS), multi-sensor fusion, and GIS parameter grounding.

## Related Work & Insights
- **vs GAIA / WebArena**: GAIA and WebArena test generalist tool use in synthetic web/software environments; DORA introduces continuous spatiotemporal coordinates, multi-spectral/SAR remote sensing, and topological physical constraints.
- **vs Earth-Agent / OpenEarthAgent**: Existing geospatial agents address broad earth observation QA and general map retrieval; DORA focuses specifically on disaster operational pipelines with higher compositional complexity and physical urgency.
- **vs xBD / DisasterM3**: Traditional disaster datasets evaluate single-model building damage segmentation or single-turn VQA; DORA repurposes these imagery assets into multi-step agentic workflows spanning perception, routing, and synthesis.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering agentic benchmark spanning the entire operational disaster response pipeline with standardized MCP tools.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 13 frontier LLMs, multiple agent scaffolds, input modalities, and diagnostic protocols.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous task formalization, clear mathematical definitions of evaluation operators, and in-depth failure attribution.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational testbed for deploying trustworthy AI agents in humanitarian assistance and disaster management.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] LITMUS: Benchmarking Behavioral Jailbreaks of LLM Agents in Real OS Environments](litmus_benchmarking_behavioral_jailbreaks_of_llm_agents_in_real_os_environm.md)
- [\[NeurIPS 2026\] CyBiasBench: Benchmarking Bias in LLM Agents for Cyber-Attack Scenarios](https://en.papernotes.org/NeurIPS2026/llm_agent/cybiasbench_benchmarking_bias_in_llm_agents_for_cyber-attack_scenarios/)
- [\[NeurIPS 2026\] GroupMemBench: Benchmarking LLM Agent Memory in Multi-Party Conversations](groupmembench_benchmarking_llm_agent_memory_in_multi_party_conversations.md)
- [\[NeurIPS 2026\] ContractBench: Can LLM Agents Preserve Observation Contracts?](contractbench_can_llm_agents_preserve_observation_contracts.md)
- [\[ACL 2026\] FedGUI: Benchmarking Federated GUI Agents across Heterogeneous Platforms, Devices, and Operating Systems](../../ACL2026/llm_agent/fedgui_benchmarking_federated_gui_agents_across_heterogeneous_platforms_devices_.md)

</div>

<!-- RELATED:END -->

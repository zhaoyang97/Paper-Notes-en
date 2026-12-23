---
title: >-
  [Paper Note] MorphFlow: Dynamic Test-Time Topology Optimization for Agentic Workflow Orchestration
description: >-
  [AAAI2027][LLM Evaluation][Agent Orchestration] MorphFlow edits executable workflows at test time and reports an average score of 80.64% across five benchmarks.
tags:
  - AAAI2027
  - LLM Evaluation
  - Agent Orchestration
  - Test-Time Topology Optimization
  - Typed DAGs
  - Dueling-DQN
content_hash: f9d07329843b7d1c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_agent/morphflow_dynamic_test-time_topology_optimization_for_agentic_workflow_orchestra/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_agent/morphflow_dynamic_test-time_topology_optimization_for_agentic_workflow_orchestra/) for clean math rendering, diagrams, and cross-venue search.

# MorphFlow: Dynamic Test-Time Topology Optimization for Agentic Workflow Orchestration

**Conference**: AAAI2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.09006](https://arxiv.org/abs/2612.09006)  
**Area**: LLM Agent  
**Keywords**: agent orchestration, test-time topology optimization, typed DAGs, Dueling-DQN  
**Web**: [https://en.papernotes.org/AAAI2027/llm_agent/morphflow_dynamic_test-time_topology_optimization_for_agentic_workflow_orchestra/](https://en.papernotes.org/AAAI2027/llm_agent/morphflow_dynamic_test-time_topology_optimization_for_agentic_workflow_orchestra/)  

## TL;DR

MorphFlow starts from an offline-learned workflow prior, edits the executable graph for each query at test time, and uses execution feedback to select the output, achieving an average score of 80.64% across five benchmarks.

## Background & Motivation

One agentic workflow does not fit every query. A simple programming problem may need only one generation, while an easy-to-misread output contract may justify generating, verifying, and choosing among alternatives. Methods such as AFlow amortize search across a dataset to find reusable workflows. MaAS selects architectures per query, but the result still belongs to a predefined architecture space. Neither approach directly addresses how to add a local verification step while reusing the rest of the workflow.

Generating topology per query offers another route, but producing a graph does not mean it will compile or connect the input to an output. A bad connection can break the entire workflow. Conversely, restricting changes to pruning may save compute, but cannot add verification or alternative branches when needed. MorphFlow starts from an executable structure and gives the orchestrator flexibility through typed local edits rather than asking it to write a new workflow from scratch.

**Core idea**: Learn to edit executable workflows offline, make only a few structural or parameter changes at inference time, and use execution feedback that does not require reference answers to decide whether to adopt the edited workflow.

## Method

### Overall Architecture

Offline, Typed Graph Editing defines the search space, the Query-Conditioned Policy ranks available actions, and Learning from Execution Feedback builds up a population of high-scoring prior graphs. At inference, MorphFlow first runs the highest-ranked prior. If optimization is triggered, the same frozen policy makes a bounded series of edits to the graph object, and Candidate Validation and Selection returns a task answer or code rather than the graph itself.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Typed Graph Editing"] --> B["Query-Conditioned Policy"]
    B --> C["Learning from<br/>Execution Feedback"]
    C -->|Offline artifacts| D["Test query + run prior"]
    D -->|If triggered, edit with frozen policy| E["Candidate Validation<br/>and Selection"]
    D -->|Not triggered| F["Task output"]
    E --> F
```

### Key Designs

**1. Typed Graph Editing: keep edits close to compilable structures**

MorphFlow represents a workflow as a directed acyclic graph (DAG), with typed operators as nodes and data or control dependencies as edges. An operator can wrap a large language model (LLM) call or a deterministic program, and its settings are stored as node attributes. An allowed graph must have valid start and end nodes and a path that produces an output, satisfy port types and the node budget, and use a series–parallel structure the compiler supports. Acyclicity alone is not enough: for example, an operator consuming a set of code candidates cannot follow a port that supplies only a natural-language answer.

Insert adds an operator, Fork adds a parallel branch, and Merge joins compatible branches. Prune removes a node and reconnects its neighbors, Replace changes the operator type, UpdateParam adjusts a typed attribute, and Stop ends the rollout without changing the graph. A cheap pre-screen checks local signatures, types, and the node budget without materializing every candidate graph; it does not certify the full graph. Offline, the chosen edit undergoes full validation. Failure leaves the graph unchanged, incurs a penalty, and uses one step. At test time, finalized candidates undergo a final check. The closure result in Appendix C concerns sequences of accepted offline edits from a valid seed, not all intermediate inference graphs or the correctness of their answers.

**2. Query-Conditioned Policy: read the current graph in light of the current query**

The query stays fixed along a rollout and only needs to be encoded once. The graph changes, however, so the policy must track branches already present and what each node can consume. Nodes are encoded in topological order using operator type, settings, in- and out-degree and topological position, a sentence embedding of the role description, and successor adjacency indicators. The query vector reads these nodes through multi-head cross-attention and is fused with the resulting graph context. Padded nodes are masked in attention.

The fused representation feeds a Dueling-DQN head. The state value represents the graph's overall potential, while action advantages distinguish possible next edits. Advantages are centered using only the actions surviving the current pre-screen; masked actions are excluded from action sampling and from the next-state selection in the Double-DQN target. An action is a concrete edit at a concrete node, not free text; Appendix B.4 specifies the indexing scheme. Stop is always available. Thus the controller can change its next move according to the query and earlier edits without asking the execution LLM to generate a new graph specification.

**3. Learning from Execution Feedback: train with minibatch terminal rewards and collect priors**

Each training episode samples a seed from the population. The policy sees only one anchor query from the minibatch, matching the single-query inference interface, but a normally finalized graph is executed on the full minibatch. The terminal reward includes task utility and a bonus for improving over the seed, with penalties for low execution reliability, LLM token cost, and nodes or edges above soft size thresholds. Reliability is the fraction of cases that compile, execute, and parse, not the fraction of correct answers. Valid intermediate edits have no immediate reward; an invalid final edit receives only a penalty and the graph is not executed for a terminal reward.

One execution typically reveals whether a whole edit sequence was worthwhile, not which individual edit helped. Training propagates the final step's reward back to earlier transitions with exponential decay before storing them in the replay buffer. A separate fixed training subset gives comparable utility scores to graphs from different episodes. A finalized graph is eligible for the population only if it matches or beats its seed on that subset, and the population keeps the top $K$. Seed sampling mixes a high-utility bias with uniform sampling to preserve exploration. The two rankings serve different ends: the training reward teaches cost- and reliability-aware editing, while the population is ranked only by task utility on the common subset.

**4. Candidate Validation and Selection: execute only finalized edited graphs**

The prior result determines whether another attempt is warranted. For code generation, optimization triggers only when compilation, entry-point checking, or a single public example check fails. Math and reading have no comparable executable oracle, so optimization is enabled by default. When triggered, the frozen policy greedily runs one rollout of at most 4 edits by default; Stop can end it earlier. Editing does not call an LLM, but executing the prior and the final candidates that pass checks is not free. Candidates must pass structural validation, compilation, execution, and output parsing. Passing the public correctness test is a scoring signal, not a condition for structural feasibility.

Equation (8) combines a quality proxy, execution cost, and an expansion term relative to the prior:

$$
S(G,q,h)=\widehat U(G,q,h)-\lambda_{\mathrm{tok}} C(G,q)+\bigl(\lambda_d\widehat d(q)-\beta\bigr)[|V(G)|-|V(G_{\mathrm{pri}})|]_+.
$$

Here $C$ is token cost, $[x]_+=\max(0,x)$, and difficulty $\widehat d$ is the word count divided by 140 and capped at 1. Adding nodes increases the score only if the difficulty term offsets the fixed penalty. The expansion term is zero without added nodes, so it does not directly reward pruning. The quality proxy $\widehat U$ uses compilation, runtime, graph validity, entry-point, and public-test signals for code. For math it uses the highest agreement fraction among normalized answers already sampled by the graph and a nonempty-output signal. For reading it checks whether a well-formed answer span was extracted and whether the output is nonempty. None of these signals reads the held-out reference answers.

If all edited candidates are infeasible, the system returns the prior output, even if the prior failed as well; structural guarantees are therefore conditional. For code, a feasible prior is replaced only if a candidate clears the score margin; if the prior is infeasible, the highest-scoring feasible candidate wins. The source gives different accounts for math and reading: the main algorithm requires a candidate to score at least the prior score plus $\delta$ unless the prior is infeasible, while Appendix A.4 says that with $\delta=0$, a feasible edited candidate is selected whenever one exists. These rules are not equivalent, and the text alone does not establish which the implementation follows.

### A Worked Example

The MBPP `max_aggregate` problem asks for the name with the highest total score and that total. The prior spends 205 tokens producing code that returns only 212, but the public example expects `('A', 212)`, triggering editing. The policy adds a parallel generation branch, sets it to produce 5 candidates, joins the branches with a verifier, and inserts a candidate fallback operator. The graph grows from 3 nodes and 2 edges to 6 nodes and 6 edges.

The finalized graph uses 1,874 tokens to execute. Of the 5 candidates from the new branch, 3 pass the public example; the workflow forwards an implementation that satisfies the return-value contract. This shows how local editing can add a verification path, not that a single public example can rule out errors on other inputs (§4.5, Figure 5, Appendix E).

### Loss & Training

Training uses experience replay and Huber loss to fit masked Double-DQN targets. The online network picks an action from the next state's pre-screened set, the target network values that action, and terminal transitions do not bootstrap. Each benchmark uses 300 episodes, at most 4 edits per episode, a reward minibatch of 8, a population of 5 graphs, and a node budget of 10. The trainable policy has 870,153 parameters (3.48 MB in FP32), excluding the frozen all-MiniLM-L6-v2 sentence encoder. Its hidden width is 256 and cross-attention has 4 heads (§4.1, Appendix A).

## Key Experimental Results

### Main Results

Table 1 uses a fixed split of approximately 1:4 for policy training and held-out testing, with gpt-4o-mini as the main execution backbone. Values are means of three independent runs. Code-executing methods receive the same public example; evaluation still uses held-out correctness checks. The differences below are percentage points relative to the listed baseline, not the arrows relative to IO in the source table.

| Dataset | Metric | MorphFlow (%) | Strongest baseline (%) | Difference (points) |
|---|---|---:|---|---:|
| MBPP | pass@1 | 89.44 | FlowSteer 85.34 | +4.10 |
| HumanEval | pass@1 | 93.89 | MaAS 92.85 | +1.04 |
| MATH | Accuracy | 52.67 | FlowSteer 54.73 | -2.06 |
| GSM8K | Accuracy | 92.70 | MaAS 92.30 | +0.40 |
| HotpotQA | F1 | 74.52 | AFlow 73.50 | +1.02 |
| Five-task average | Equally weighted metric average | 80.64 | FlowSteer 78.01 | +2.63 |

MorphFlow ranks first on four of the five benchmarks, but trails FlowSteer on MATH accuracy (52.67% vs. 54.73%). On MATH, MorphFlow uses 2.10M inference tokens compared with 3.20M for FlowSteer. MorphFlow uses 13.12M offline tokens; FlowSteer's fine-tuning cost for its 8B controller is not measured on the same basis (Table 2).

### Ablation Study

Table 5 compares the prior, fixed-topology resampling, and graph editing. Token counts are inference totals over each test set. Fixed-topology resampling uses the same candidate selection procedure without changing the workflow connections.

| Config | MBPP pass@1 (%) | MBPP tokens | MATH accuracy (%) | MATH tokens |
|---|---:|---:|---:|---:|
| No prior, edits from the minimal seed ($R=1$) | 85.63 | 568k | 50.21 | 1.74M |
| Prior only | 87.97 | 612k | 51.03 | 1.93M |
| Fixed-topology resampling ($R=1$) | 88.26 | 799k | 52.06 | 1.99M |
| Fixed-topology resampling ($R=2$) | 88.37 | 984k | 52.26 | 2.05M |
| Random masked edits ($R=1$) | 88.56 | 851k | 49.59 | 2.16M |
| Full MorphFlow ($R=1$) | 89.44 | 730k | 52.67 | 2.10M |

### Key Findings

- Learned edits do more than sample another answer. Against fixed-topology resampling ($R=1$), MBPP gains 1.18 points with fewer tokens, while MATH gains 0.61 points with more tokens. Structural edits alone gain 1.18 points on MBPP and 1.23 on MATH; parameter edits reproduce the 0.47-point F1 gain on HotpotQA (Table 8). The +7.88 for HotpotQA in Table 6 is normalized exact match, not directly comparable to the F1 gain.
- Optimization triggers on only 26.10% of MBPP queries, averaging 1.26 workflow executions per query. It is always on for MATH, which averages 2.00 executions. In Table 7, increasing MATH rollouts from 2 to 3 leaves accuracy at 52.88% while raising tokens from 2.26M to 2.43M, supporting a single rollout by default.
- The MBPP error analysis counts 36 content errors and 0 structural failures for MorphFlow, against 45 content errors and 5 structural failures for FlowSteer (Table 10). Zero structural failures in this experiment does not imply correct answers or guarantee that arbitrary tasks will never fail.
- With policy and prior frozen, switching to DeepSeek-V3.1 or Qwen3-235B-A22B improves over prior-only execution in three of four backbone–task settings. Qwen3 on MBPP drops from 96.18% to 95.89% (Table 9), so gains do not hold for every backbone change.

## Highlights & Insights

- Separate whether a workflow can run from whether it should replace the prior. Types and compilation rule out infeasible candidates before quality ranking. A failed public example can motivate more search without being mistaken for an unexecutable graph.
- Conditioning on one query but evaluating the terminal graph on a batch lets the policy respond to individual queries without making the terminal reward depend on just one problem. The shuffled-query and anchor-only reward controls in Appendix Table 15 test these choices separately.
- The expansion threshold and candidate validation make different decisions: the former changes how added nodes affect ranking; the latter determines whether a result can enter the ranking at all. For benign tasks such as document extraction, the same distinction could be retained while substituting a locally checkable output contract for the task proxy.

## Limitations & Future Work

- A predefined operator library and series–parallel DAGs with at most 10 nodes do not cover cyclic, multi-turn interactions. Switching task domains requires a new typed library and proxy, policy retraining, and a rebuilt prior. Open-ended multimodal orchestration is a future direction, not an experimental result.
- Word count is a coarse difficulty proxy, and multiple math samples can agree on the wrong answer. Future comparisons could hold token budgets fixed, test alternative observable difficulty signals, and report cases where replacement turns a correct answer into an incorrect one.
- The MATH token frontier and latency comparisons on two benchmarks reflect specific execution conditions. An editor that makes no LLM calls does not make all workflow execution cheap. The discrepancy on open-ended replacement between the main text and appendix also needs clarification from the implementation.

## Related Work & Insights

- **vs AFlow / MaAS**: AFlow searches for reusable workflows, while MaAS selects a graph from a supernet per query. MorphFlow starts from a reusable graph and makes budgeted local edits, separating whether the workflow can be changed from whether it is worth executing again.
- **vs FlowSteer**: Both edit workflows progressively. MorphFlow uses a small value network, discrete typed actions, and an executable prior; FlowSteer uses a fine-tuned orchestrator for progressive canvas editing. FlowSteer nevertheless achieves higher MATH accuracy here.

## Rating

- Novelty: 4/5. It combines typed local edits, an executable prior, and budgeted test-time structural selection.
- Experimental Thoroughness: 4/5. It controls for fixed-graph resampling and random edits and includes transfer and cost comparisons, but does not test open-ended tasks.
- Writing Quality: 4/5. The method, controls, and execution trace can be read together, although the open-ended replacement rule differs between the main text and appendix.
- Value: 4/5. The approach is directly relevant to agentic workflows with stable runtime interfaces and inexpensive verification signals.

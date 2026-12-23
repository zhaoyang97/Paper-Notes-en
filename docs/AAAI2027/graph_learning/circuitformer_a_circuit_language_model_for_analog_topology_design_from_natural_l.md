---
title: >-
  [Paper Note] CircuitFormer: A Circuit Language Model for Analog Topology Design from Natural Language Prompt
description: >-
  [AAAI2027][Graph Learning][Circuit Topology] CircuitFormer learns a graph vocabulary for analog circuits and generates SPICE topologies from natural language, achieving 80% structural Pass@1 on CircuitBench-100.
tags:
  - AAAI2027
  - Graph Learning
  - Analog Circuit Topology
  - Graph Tokenization
  - Netlist Generation
content_hash: 7e038061657a7b21
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/graph_learning/circuitformer_a_circuit_language_model_for_analog_topology_design_from_natural_l/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/graph_learning/circuitformer_a_circuit_language_model_for_analog_topology_design_from_natural_l/) for clean math rendering, diagrams, and cross-venue search.

# CircuitFormer: A Circuit Language Model for Analog Topology Design from Natural Language Prompt

**Conference**: AAAI2027 (acceptance reported by the authors only)  
**arXiv**: [2605.05773](https://arxiv.org/abs/2605.05773)  
**Code**: [https://github.com/touhid314/CircuitFormer](https://github.com/touhid314/CircuitFormer)  
**Area**: Graph Learning  
**Keywords**: analog circuit topology, graph tokenization, graph grammar, netlist generation  
**Web**: [https://en.papernotes.org/AAAI2027/graph_learning/circuitformer_a_circuit_language_model_for_analog_topology_design_from_natural_l/](https://en.papernotes.org/AAAI2027/graph_learning/circuitformer_a_circuit_language_model_for_analog_topology_design_from_natural_l/)  

## TL;DR

CircuitFormer encodes analog circuit connectivity as expandable graph tokens and generates SPICE topologies from natural language, achieving 80% structural Pass@1 on CircuitBench-100.

## Background & Motivation

Each line in an analog circuit netlist describes a device and its terminal connections, but line order is not part of the circuit. Renaming instances and reordering lines can leave the underlying graph unchanged. With byte pair encoding (BPE), recurring strings need not represent the same subcircuit, and the same subcircuit can appear as different strings. AnalogGenie already serializes circuits structurally, but its instance vocabulary still grows with the maximum device count, and the model does not accept natural language as a condition.

Training pairs are another obstacle: design descriptions are often in textbook prose or captions, while the topology is in a schematic. Text or netlists alone do not teach a model to map a requested structure to connections among terminals. The paper limits its scope to generating established classes of circuit topologies, leaving device sizing, model parameters, and process implementation out of the generation task.

**Core idea**: learn reusable subcircuit tokens from graphs, train a conditional generator on paired descriptions and topologies, and reconstruct connectivity from the predicted token sequence.

## Method

### Overall Architecture

At training time, schematic–text pairing supplies examples, and topology normalization and subcircuit mining turn the netlists into a graph grammar and target sequences for cross-attention generation. At inference time, the generator takes only a natural language prompt and predicts graph tokens, which topology reconstruction expands into a SPICE netlist. It does not need a schematic or the vision-language model used to build the dataset.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    S["Textbook schematics and pages"] --> A["Schematic–Text Pairing"]
    A -->|Training netlists| B["Topology Normalization"]
    B --> C["Subcircuit Mining"]
    C -->|Training targets| D["Cross-Attention Generation"]
    A -->|Training descriptions| D
    P["Natural language prompt"] -->|Inference input| D
    D -->|Predicted graph tokens| E["Topology Reconstruction"]
    C -->|Learned graph grammar| E
    E --> F["SPICE topology netlist"]
```

### Key Designs

**1. Schematic–Text Pairing: use the image and the page for different evidence**

DocLayout-YOLO crops figures from rasterized pages, and a lightweight vision-language model (VLM) filters out non-schematics, such as signal plots and block diagrams. Gemini 3 receives both the resulting schematic crop and the full page. The crop defines which circuit to parse, while the page provides context from captions, device labels, and functional descriptions. The outputs are a netlist, possible names, and a natural language description, rather than a topology inferred from textbook prose alone.

After cleanup, candidate netlists are run in Ngspice. Those with convergence failures or syntax errors are removed. A netlist that simulates does not necessarily match the source schematic, so the authors separately inspected the connections of 300 randomly sampled examples against their source images (Table 2). The pipeline produced 31,341 netlists from 62 books; the filtered subset used for model training and validation was smaller.

**2. Topology Normalization: discard instance names without losing branch identity**

CKT removes comments and simulation directives, joins continuation lines, and maps nodes to consecutive integers with node 0 reserved for ground. Device instance names collapse to SPICE type prefixes; for example, different resistors share one type token, but their connections still distinguish their occurrences. NMOS and PMOS, or NPN and PNP, are not distinguished when that distinction depends on the model definition. Original parameter values are not restored either.

Current-controlled sources and mutual inductors are exceptions to straightforward name removal. They reference another branch by instance name, and the endpoints alone cannot pick out one branch among parallel branches. CKT inserts a dedicated dummy node into the referenced branch and rewrites the reference as a start-node, dummy-node, end-node triplet. The middle node identifies the branch; it is not an extra physical node in the final circuit.

**3. Subcircuit Mining: merge only patterns that repay the cost of a rule**

CKT searches the disjoint union of the training circuit graphs for adjacent element pairs that share at least one node. A shared-node mask distinguishes connection patterns such as series and parallel. For a candidate $d$, the paper estimates the description-length gain as:

$$
\operatorname{Gain}(d)=(S_d-1)F_d-S_d.
$$

$S_d$ counts the primitive devices in the candidate, including those inside existing macros, and $F_d$ counts non-overlapping occurrences. The first term estimates reuse savings; the second charges for a new rule. Mining also imposes a minimum frequency and a maximum number of external ports. The best eligible pattern is replaced with a macro edge whose port bindings preserve its connections to the rest of the circuit. CKT thus identifies reusable subcircuits from their shared-node patterns and stores how they attach to the surrounding circuit in macros with external ports.

Later candidates can include previous macros, giving the graph grammar a hierarchy. Mining terminates once it reaches the target vocabulary or no candidate meets the gain threshold. The vocabulary is $O(1)$ in the device count only when the node and macro-rule bounds are fixed. This does not imply constant sequence length or runtime, or support for arbitrary numbers of nodes.

**4. Cross-Attention Generation: condition circuit connectivity on the prompt**

A 110M-parameter MPNet encoder uses WordPiece for natural language, while a GPT-2-based decoder autoregressively generates circuits with the CKT vocabulary. Decoder self-attention reads earlier netlist tokens, and cross-attention in each block reads the encoder representations, allowing subsequent devices and terminal connections to depend on the prompt. The reported decoder has 24 layers, a hidden dimension of 1020, and 12 heads; the full model has 511M parameters.

At training time, the device lines are shuffled each time an example is seen. This can change the target sequence without changing the reconstructed graph. Rather than enforcing permutation invariance in the token sequence, it exposes the model to different orderings of the same graph so that fixed line order is less useful for prediction.

**5. Topology Reconstruction: turn external port bindings back into a netlist**

In Appendix B, reconstruction first expands macros using a queue: for each macro, look up its rule, bind external ports to concrete nodes, and enqueue the expanded edges until only primitive devices remain. Reconstruction then merges branches split by dummy nodes, resolves named branch references for controlled sources and mutual inductors, and assigns canonical instance names and placeholder values. Losslessness here means reversibility of the normalized topology, not recovery of the original text or electrical parameters.

### A Worked Example

Figure 6 in Appendix A uses a prompt requesting a three-stage ring oscillator built from CMOS inverters. The generator must produce graph tokens that reconstruct three inverter stages and a closed loop rather than describe the operating principle in prose. Topology reconstruction turns the predicted tokens into a netlist. Figure 6 illustrates the topology; it does not establish a particular oscillation frequency or startup behavior.

### Loss & Training

Removing netlists with `X` subcircuit calls leaves 18,011 netlists, split 94% / 6% for training and validation. The decoder first learns by unconditional causal language modeling for 100 epochs at $5\times10^{-5}$. After the pretrained encoder is attached, both backbones are frozen and only the newly added cross-attention layers are trained for 25 epochs. Finally, all parameters are unfrozen for 75 epochs of end-to-end fine-tuning with target-token cross-entropy at $2\times10^{-5}$. The optimizer is AdamW with 10% linear warmup.

## Key Experimental Results

### Main Results

CircuitBench-100 contains 100 tasks across 10 categories. A generation succeeds only if it passes every structural assertion for the task, covering device counts, required motifs, and connectivity. It need not match the reference netlist verbatim. Validity is the fraction of outputs that run in Ngspice with placeholder values and models without syntax or convergence failures; it is not a measure of meeting design performance targets.

| Model (Table 4, selected rows) | Structural Pass@1 | Structural Pass@5 | Validity |
|---|---:|---:|---:|
| GPT-OSS | 66% | 68% | 90% |
| DeepSeek V3.2 | 60% | 62% | 94% |
| AnalogCoder | 72% | 78% | 96% |
| CircuitFormer | 80% | 85% | 100% |

On CircuitBench-100, CircuitFormer reaches 80% / 85% structural Pass@1 / Pass@5, with 100% Ngspice validity under placeholder parameters. Its structural scores are 14 and 17 percentage points above GPT-OSS and 8 and 7 points above AnalogCoder, respectively. CircuitFormer's Pass@1 uses the top beam from a width-4 beam search; Pass@5 uses 5 independent samples at temperature 0.8. The direct LLM baselines use API-default decoding for Pass@1, and the two columns are not increments under one common sampling strategy.

### Ablation Study

| Config (Table 5) | Validity | Structural success rate | LLM-as-judge success rate |
|---|---:|---:|---:|
| Full model | 100% | 80% | 83% |
| Replace CKT with standard BPE (2,000 tokens) | 98% | 69% | 70% |
| Remove line shuffling | 98% | 19% | 23% |

Gemini 3 as an LLM judge provides a separate measure. On 100 generations randomly sampled from a pool of outputs from the evaluated models, agreement with a human expert reached Cohen's $\kappa$ of 0.81. This measures agreement with expert labels, not the structural assertion pass rate.

### Key Findings

- Removing line shuffling lowers structural success by 61 percentage points but validity by only 2 points. A simulatable netlist does not necessarily connect devices as requested.
- Table 3 uses topology-only inputs. Compression ratio divides the total raw topology characters by the total tokens produced; sequence length reduction is one minus the ratio of average CKT tokens to average baseline tokens, expressed as a percentage. With 512 tokens, CKT reaches a compression ratio of 2.54 and uses 57.1% fewer tokens than Tiktoken. The 5,139-token vocabulary compresses further, but LLM-as-judge success in Figure 5 peaks at 512. The Tiktoken baseline in Table 3 is not the retrained BPE tokenizer in Table 5.
- The manual audit in Table 2 reports 95.0% whole-netlist accuracy and 99.25% element-level accuracy. A few wrong connections can invalidate an entire example, and simulation filtering does not remove all such label noise.

## Highlights & Insights

- A dummy node serves as a branch identifier, so anonymization does not conflate parallel branches. This is a way to preserve references between entities, not just standardize device spelling.
- A macro encodes both a repeated structure and its external interface, while line shuffling exposes multiple linear sequences. The former reduces representational redundancy; the latter avoids assuming there is exactly one correct line order.

## Limitations & Future Work

- The model generates topology without faithfully restoring device polarity, models, or values, and training excludes `X` subcircuit calls. Engineering validation still requires actual devices, sizing, biasing, and performance simulation. A 100% validity rate does not certify process readiness or manufacturability.
- The nearest-neighbor prompt cosine distance in Appendix D.1 only measures description similarity. Across 33,872 unique descriptions, the minimum distance is 0.0734 and the mean is 0.2157. These distances cannot rule out isomorphic training topologies. A follow-up test could split examples by graph isomorphism class and source textbook.
- The text cache includes appendix prose, tables, and captions but not schematic images. The example is described from captions and readable text, without independent inspection of graphical connections.

## Related Work & Insights

- **vs AnalogGenie**: Both represent topology explicitly. AnalogGenie lacks natural language conditioning, whereas CircuitFormer generates a graph-grammar representation from language and avoids a vocabulary of instance names that grows with device count.
- **vs LaMagic**: LaMagic conditions on a structured vector, while CircuitFormer lets users specify a desired structure in language. Its topology-focused evaluation should not replace evaluation against numerical design specifications.
- **vs AnalogCoder**: AnalogCoder uses a general-purpose model for training-free code generation; CircuitFormer invests in a corpus and tokenizer before deployment. Their benchmark scores are comparable as reported, but training and inference costs were not normalized.

## Rating

- Novelty: 4/5. The graph grammar preserves external ports and controlling references rather than simply compressing SPICE strings.
- Experimental Thoroughness: 4/5. The paper compares models, measures compression, and includes ablations, but lacks a generalization test that isolates topology families.
- Writing Quality: 4/5. The paper and appendices describe encoding, generation, and inversion, and distinguish the evaluation criteria.
- Value: 4/5. The dataset and benchmark support an inspectable language-to-topology workflow, although they do not cover the full circuit design process.

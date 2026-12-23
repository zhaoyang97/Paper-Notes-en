---
title: >-
  [Paper Note] LIBERO-Para: A Diagnostic Benchmark and Metrics for Paraphrase Robustness in VLA Models
distinctions: [Oral]
description: >-
  [EMNLP 2026][Robotics & Embodied AI][Paraphrase Robustness] Addressing the severe overfitting to rigid instruction phrasings during data-scarce downstream fine-tuning of Vision-Language-Action (VLA) models, this paper presents LIBERO-Para—the first controlled benchmark that decouples action expressions (10 types) and object references (3 types) into 43 fine-grained variation categories across 4,092 instructions. Introducing the difficulty-aware metric PRIDE, the study reveals an across-the-board 22–52 pp drop across seven VLA configurations, identifies object grounding as the primary bottleneck, and demonstrates that 80–96% of failures stem from planning-level trajectory divergence rather than motor execution errors.
tags:
  - "EMNLP 2026"
  - "Robotics & Embodied AI"
  - "Vision-Language-Action (VLA)"
  - "Paraphrase Robustness"
  - "PRIDE Metric"
  - "Embodied Benchmark"
date: 2026-11-08
content_hash: 93fe7bda55255e6c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/robotics/libero_para_a_diagnostic_benchmark_and_metrics_for_paraphrase_robustness_in_vla_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/robotics/libero_para_a_diagnostic_benchmark_and_metrics_for_paraphrase_robustness_in_vla_/) for clean math rendering, diagrams, and cross-venue search.

# LIBERO-Para: A Diagnostic Benchmark and Metrics for Paraphrase Robustness in VLA Models

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.101/)  
**Code**: [https://github.com/cau-hai-lab/LIBERO-Para](https://github.com/cau-hai-lab/LIBERO-Para)  
**Area**: Robotics & Embodied AI  
**Keywords**: Vision-Language-Action models, paraphrase robustness, embodied benchmark, PRIDE metric, task identification  
**Web**: [https://en.papernotes.org/EMNLP2026/robotics/libero_para_a_diagnostic_benchmark_and_metrics_for_paraphrase_robustness_in_vla_/](https://en.papernotes.org/EMNLP2026/robotics/libero_para_a_diagnostic_benchmark_and_metrics_for_paraphrase_robustness_in_vla_/)  

## TL;DR
This paper introduces LIBERO-Para, the first controlled diagnostic benchmark that independently decouples action and object expressions to evaluate paraphrase robustness in Vision-Language-Action (VLA) models, alongside PRIDE, a difficulty-grounded deviation metric. Across seven diverse VLA configurations, the study exposes a pervasive 22–52 percentage point performance drop, demonstrates that object lexical variation acts as the primary bottleneck, and proves via DTW trajectory analysis that 80–96% of failures stem from planning-level task identification divergence rather than motor control execution.

## Background & Motivation
Vision-Language-Action (VLA) models represent a prominent paradigm in robotic manipulation, uniting large-scale pre-trained vision-language model (VLM) backbones with low-level robotic action decoders. While pre-training on broad web-scale and robot data imparts rich multimodal representations, real-world deployment across specialized environments—such as domestic kitchens, workshops, and offices—inevitably demands downstream fine-tuning. Because collecting high-fidelity robotic demonstration trajectories is labor-intensive and costly, practitioners must rely on data-scarce fine-tuning setups. Under these regimes, models rapidly overfit to the exact, idiosyncratic instruction phrasings present in the training demonstrations, catastrophically degrading the general linguistic knowledge originally embedded in their pre-trained foundations. Consequently, when deployed in dynamic environments where human operators naturally express tasks through varied syntactic forms, synonyms, or indirect speech acts, VLA models fail unpredictably.

Standard robotic evaluation suites, notably the widely adopted LIBERO benchmark, evaluate policies using the exact same instructions seen during training. These benchmarks test visual generalization to novel camera angles, lighting conditions, or spatial arrangements, leaving linguistic generalization completely unchecked. Although recent efforts have attempted to incorporate language variations into VLA evaluation, they suffer from critical design shortcomings. Existing benchmarks either treat paraphrasing as one axis among broad, unisolated multimodal perturbations, or reduce it to unstructured, sentence-level black-box rephrasings without linguistic categorization. Worse, several works conflate linguistic variation with task-level semantic alterations—such as switching the targeted object—thereby corrupting the evaluation of pure linguistic robustness. Furthermore, the conventional binary success rate assigns equal credit to trivial surface changes and pragmatically challenging reformulations, hiding how fragile models truly are under complex language.

To close these gaps, the authors examine the intrinsic linguistic anatomy of tabletop manipulation commands, where action verbs and target object references serve as the core semantic pillars. **Core idea: build a controlled, meaning-preserving diagnostic benchmark, LIBERO-Para, that independently varies action expressions across 10 lexical, structural, and pragmatic types and object references across 3 lexical types into a 43-cell matrix of 4,092 instructions, coupled with PRIDE—a difficulty-aware robustness metric combining keyword semantic similarity with dependency-tree edit distance—to systematically pinpoint whether VLA failures stem from semantic grounding or motor execution.**

## Method

### Overall Architecture
LIBERO-Para is built on top of LIBERO-Goal, an environment specifically designed such that all tasks initialize from an identical scene state, rendering linguistic understanding the sole discriminative cue for task identification. The benchmark pipeline consists of three interconnected modules: a four-stage LLM-assisted generation and verification workflow that synthesizes meaning-preserving paraphrases across orthogonal action and object axes; the PRIDE metric that quantifies composite linguistic deviation via keyword preservation and syntactic tree edit distance; and a Dynamic Time Warping (DTW) trajectory clustering algorithm that classifies failures into execution-level deviations (Near-GT) and planning-level task identification divergences (Far-GT).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Original Robotic Instruction and Scene Initial State"] --> B["Two-Axis Benchmark Generation<br/>Action Axis 10 Types × Object Axis 3 Types<br/>Generator-Verifier-Merger-Verifier Pipeline"]
    B --> C["PRIDE Evaluation Metric<br/>Keyword Similarity S_K + Dependency-Tree Distance S_T<br/>Difficulty-Weighted Paraphrase Distance Combined with Success"]
    C --> D["Trajectory-Based DTW Diagnosis<br/>Resampled 3D End-Effector Paths vs Pseudo-GT<br/>Classify Near-GT Execution Errors vs Far-GT Planning Divergences"]
    D --> E["Comprehensive VLA Paraphrase Robustness & Failure Attribution"]
```

### Key Designs

**1. Two-Axis Benchmark Generation: Controlled Decoupling of 43 Fine-Grained Action and Object Paraphrase Types**

To isolate meaning-preserving variation from task semantics, LIBERO-Para draws upon the Extended Paraphrase Typology (EPT) and Ervin-Tripp directive speech-act categories, retaining 13 atomic types tailored specifically for robotic imperative commands while excluding types that induce semantic drift or morphological ambiguity. The taxonomy separates instructions into two orthogonal dimensions:
- **Action Axis (10 types)**: Lexical variations (manner adverb addition, contextual same-polarity substitution, habitual same-polarity substitution); Structural variations (sentence coordination, temporal/purpose subordination); and Pragmatic variations spanning five indirect directive categories (need statements, embedded modal imperatives, permission requests, question directives, and situational hints).
- **Object Axis (3 types)**: Lexical modifications of target noun phrases (functional attribute addition, contextual same-polarity substitution, habitual same-polarity substitution).

Combining these axes yields 43 fine-grained cells: 1 original baseline, 10 action-only types, 3 object-only types, and 30 compositional combinations. To prevent hallucination and maintain rigorous experimental control, generation proceeds via a four-stage role-assigned LLM pipeline (Gemini 2.5 Pro):
- **Axis-wise Generator**: Rewrites only the specified component under strict constraints forbidding extraneous spatial or visual descriptors;
- **Axis-wise Verifier**: Filters candidates for grammatical naturalness, strict meaning preservation, and lexical disambiguation against physical tabletop assets;
- **Paraphrase Merger**: Seamlessly combines validated single-axis variations into compound instructions;
- **Merge Verifier**: Validates overall naturalness and ensures both components have been successfully transformed.

The resulting dataset encompasses 4,092 verified paraphrased instructions across 10 core LIBERO-Goal manipulation tasks (~100 samples per cell), verified by a 15-annotator human study achieving a high Gwet's AC1 inter-rater agreement score of 0.854.

**2. PRIDE Metric: Difficulty-Aware Robustness Index Disentangling Keyword Semantic Shift and Structural Tree Distance**

Conventional NLP distance metrics (e.g., BLEU, METEOR, BERTScore) are poorly matched to grounded robotic commands. In manipulation tasks, altering a critical object noun (e.g., swapping "stove" for "range") severely degrades visual grounding, whereas prepending a sentence-level adverb (e.g., "carefully") leaves the core directive intact. BLEU fluctuates erratically on short imperatives, while METEOR collapses under structural transformations like coordination when keywords are preserved.

To capture this asymmetric reality, the authors formulate the PRIDE (Paraphrase Robustness Index in Robotic Instructional DEviation) metric. PRIDE decomposes linguistic deviation into two complementary components: Keyword Similarity $S_K$ and Structural Similarity $S_T$. Given content word sets $O=\{o_1,\dots,o_n\}$ and $P=\{p_1,\dots,p_m\}$ extracted from the original and paraphrased instructions respectively, Sentence-BERT embeddings $e(\cdot)$ measure content preservation:

$$S_K(O, P) = \frac{1}{n}\sum_{i=1}^{n}\max_{j\in\{1,\dots,m\}}\cos(e(o_i), e(p_j))$$

To capture syntactic restructuring independently of lexical choice, dependency trees $T_O$ and $T_P$ are constructed using Part-of-Speech (POS) tags as node labels and grammatical dependencies as edge labels. Structural similarity $S_T$ is computed via Tree Edit Distance (TED) normalized by total tree size:

$$S_T(T_O, T_P) = 1 - \frac{\text{TED}(T_O, T_P)}{|T_O| + |T_P|}$$

The composite Paraphrase Distance $PD$ combines both factors via a diagnostic weighting parameter $\alpha \in [0, 1]$ (neutral default $\alpha=0.5$):

$$PD = 1 - [\alpha S_K(O, P) + (1-\alpha) S_T(T_O, T_P)], \quad \text{PRIDE} = \begin{cases} PD, & \text{task success} \\ 0, & \text{task failure} \end{cases}$$

Conditioning the score on task success assigns zero credit to failed episodes, while successfully executed tasks earn credit proportional to their linguistic difficulty. Consequently, models that succeed only on trivial paraphrases and collapse on difficult ones exhibit large overestimation gaps when evaluated with raw success rates.

**3. Trajectory-Based DTW Diagnosis: Dissecting Planning-Level Task Divergence from Execution-Level Control Errors**

To establish whether VLA failures arise during motor execution of a correctly understood task or from selecting an entirely erroneous task plan at the outset, the paper introduces a spatial trajectory classification algorithm based on Dynamic Time Warping (DTW). Because successful demonstrations in LIBERO-Goal traverse an exceptionally narrow spatial corridor with minimal variance, the arithmetic mean of all successful 3D end-effector (EEF) trajectories for a given task serves as a robust pseudo Ground-Truth (GT) path $\tau^{\text{GT}}$.

All successful and failed trajectories are linearly resampled to $K=50$ time-steps across their 3D Cartesian coordinates $(x, y, z)$. For each task, an empirical decision boundary $\tau_t$ is established as the maximum normalized DTW distance observed among successful rollouts:

$$d_i = \text{DTW}(\tau'_i, \tau^{\text{GT}}), \quad \tau_t = \max_{e_j \in S_t} d_j$$

Any failed rollout with $d_i \le \tau_t$ tracked the pseudo-GT closely and failed only due to fine motor errors or terminal grasp slips, receiving a **Near-GT (execution-level)** classification. Conversely, failures with $d_i > \tau_t$ diverged significantly from the reference path, reflecting an incorrect objective target and receiving a **Far-GT (planning-level)** classification.

### Loss & Training
The benchmark is evaluated across seven distinct VLA model configurations spanning four architectural families: OpenVLA-OFT (7.5B, parallel decoding with action chunking), $\pi_{0.5}$ (3.3B, PaliGemma 2 paired with a continuous flow-matching action expert), Xiaomi-Robotics-0 (4.7B, Qwen3-VL-4B with DiT flow matching), X-VLA (0.9B, soft-prompted Florence-2), and VLA-Adapter (0.6B, Qwen2.5-0.5B with bridge-based cross-attention). Training setups cover full model fine-tuning, LoRA ($r=32, 64$), single-task vs. multi-suite data mixtures, and an expert-only variant where the base VLM is frozen while only the action expert is updated.

## Key Experimental Results

### Main Results
Each model was evaluated across 5 random seeds on the 4,092 paraphrased instructions of LIBERO-Para (over 20,000 rollout episodes per model).

| Model Configuration | Parameters | Architecture Family | LIBERO-Goal SR (%) | LIBERO-Para SR (%) | Absolute Drop (pp) | PRIDE Score | Overestimation (%) |
|---|---|---|---|---|---|---|---|
| OpenVLA-OFTgoal | 7.5B | Parallel Decoding (L1 MLP) | 97.9 | 64.7 | -33.2 | 58.8 | 9.1 |
| OpenVLA-OFTmixed | 7.5B | Parallel Decoding (L1 MLP) | 96.1 | 63.7 | -32.4 | 56.3 | 11.6 |
| $\pi_{0.5}$ (full) | 3.3B | VLM + Flow-matching Expert | 97.6 | 71.4 | -26.2 | 65.4 | 8.4 |
| $\pi_{0.5}$ (expert-only) | 3.3B (0.3B tuned) | Frozen VLM + Action Expert | 78.6 | 39.1 | -39.5 | 32.0 | 18.2 |
| X-VLA | 0.9B | Soft-prompted Transformer | 97.8 | 62.1 | -35.7 | 52.7 | 15.1 |
| VLA-Adapter | 0.6B | Bridge Cross-attention | 98.2 | 46.3 | -51.9 | 36.1 | 22.0 |
| Xiaomi-Robotics-0 | 4.7B | VLM + DiT Action Expert | 98.8 | 76.0 | -22.8 | 69.2 | 8.9 |

Across all architectures and model scales, performance degrades substantially by 22.8 to 51.9 pp. Comparing raw SR to PRIDE highlights substantial overestimation (8.4% to 22.0%), indicating that simpler paraphrases artificially inflate uniform success rates.

### Two-Axis Ablation and Failure Decomposition
Evaluating performance across decoupled cell partitions reveals the interaction between action and object variations, alongside the trajectory failure breakdown.

| Cell Group Partition | Number of Cells $n$ | Mean Success Rate (%) | Drop vs Original (pp) | Description & Key Characteristics |
|---|---|---|---|---|
| Original Baseline (None $\times$ None) | 1 | 95.0 | — | Unperturbed canonical training instructions |
| Action-only (Object: None) | 10 | 82.1 | -12.9 | Verb synonyms, coordination, subordination, and speech acts |
| Object-only (Action: None) | 3 | 78.6 | -16.4 | Exact object noun substitution (e.g., stove $\to$ range) |
| Compositional (Both Axes Varied) | 30 | 52.4 | **-42.6** | Joint action restructuring and object lexical replacement |

| Model Configuration | Near-GT Failure Rate (%) | Far-GT Failure Rate (%) | Far-GT Share of All Failures (%) |
|---|---|---|---|
| OpenVLA-OFTgoal | 1.6 | 33.7 | **95.5** |
| Xiaomi-Robotics-0 | 1.8 | 22.2 | **92.5** |
| VLA-Adapter | 4.2 | 49.5 | **92.2** |
| $\pi_{0.5}$ (full) | 2.4 | 26.2 | **91.6** |
| OpenVLA-OFTmixed | 3.3 | 33.0 | **90.9** |
| X-VLA | 5.2 | 32.7 | **86.3** |
| $\pi_{0.5}$ (expert-only) | 12.5 | 48.4 | **79.5** |

### Key Findings
- **Super-Additive Interaction**: Jointly modifying action and object expressions causes an average success rate drop of 42.6 pp, significantly exceeding the sum of single-axis degradations ($12.9 + 16.4 = 29.3$ pp). This confirms a super-additive compounding failure inaccessible to single-axis benchmarks.
- **Object Grounding Is the Primary Bottleneck**: Paraphrasing target object nouns (e.g., substituting "cooktop" for "stove") precipitates a steep drop of 19.8 to 51.0 pp across models. Because tabletop manipulation features a constrained motor primitive space (pick, place, open), models tolerate moderate verb variance; however, the unbounded lexical space of objects causes models relying on surface-level keyword memorization to collapse.
- **Failures Dominated by Planning-Level Divergence (80–96% Far-GT)**: Across all evaluated architectures, 79.5% to 95.5% of failed trajectories deviate radically from the demonstration corridor, while execution-level Near-GT failures account for under 5% in nearly all configurations. This demonstrates that models fail because paraphrased language corrupts high-level task and target identification rather than low-level physical control.
- **Cross-Benchmark Generalization on CALVIN-Para**: Evaluating two distinct CALVIN architectures (RoboFlamingo and FLOWER) under the ABCD$\to$D single-task setup reproduces all three findings: performance collapses by 39.2 pp and 41.4 pp, object paraphrasing accounts for drops of 32.6 pp and 37.7 pp, and planning-level Far-GT failures represent 93.4% and 97.1% of all failed episodes.

## Highlights & Insights
- **Linguistically Disentangled Benchmark Design**: Decomposing robotic instruction paraphrasing into two orthogonal dimensions (action speech acts vs. object entity references) establishes a fine-grained 43-cell diagnostic grid that uncovers non-linear interaction effects missed by black-box perturbation suites.
- **Robot-Centric Metric PRIDE**: By weighting Sentence-BERT content keyword matching with normalized dependency-tree edit distance, PRIDE correlates much more strongly with true task completion ($r=-0.802$) than general-purpose NLP metrics (BLEU, METEOR, BERTScore), exposing hidden robustness deficiencies.
- **Kinematic DTW Trajectory Attribution**: Using dynamic time warping on 3D end-effector paths provides unequivocal physical evidence that VLA instruction vulnerability originates in high-level semantic task mapping rather than downstream trajectory execution.

## Limitations & Future Work
- **Simulation-to-Real Domain Gap**: Evaluations were conducted within the LIBERO and CALVIN simulated tabletop environments. Real-world physical environments introduce visual clutter, sensor noise, and human presence that could interact with linguistic ambiguity in complex ways.
- **Single-Variation Assumption**: The benchmark modifies one atomic category per axis at a time, leaving compound linguistic phenomena (such as nested indirect clauses combined with spatial prepositions) to future investigation.
- **Absence of Paraphrase Data Augmentation**: The authors focus on establishing a diagnostic benchmark and intentionally omit training-time LLM paraphrase augmentation to prevent train-test data leakage.

## Related Work & Insights
- **vs. LIBERO / CALVIN**: Standard environments evaluate policies using identical, repetitive instructions between train and test distributions, measuring only spatial and visual generalization. LIBERO-Para introduces rigorous, meaning-preserving linguistic drift.
- **vs. LIBERO-PRO / LIBERO-Plus / LIBERO-X**: Prior perturbation suites treat language rephrasing as one sub-component among multimodal visual corruptions, lacking linguistic grounding or difficulty weighting. LIBERO-Para isolates language variables and uncovers the action-object super-additive effect.
- **vs. LangGap**: LangGap introduces linguistic perturbations that alter intended target objects, conflating behavioral changes with linguistic robustness. LIBERO-Para maintains strict semantic and visual equivalence.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant two-axis linguistic decoupling paired with the difficulty-grounded PRIDE metric.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across seven distinct VLA models (over 140K rollout episodes) and cross-validation on CALVIN.
- Writing Quality: ⭐⭐⭐⭐⭐ Extremely lucid methodology, systematic hypothesis testing, and compelling trajectory visualizations.
- Value: ⭐⭐⭐⭐⭐ Pinpoints an urgent, overlooked vulnerability in modern embodied AI, establishing a clear diagnostic standard for instruction-following robotics.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] LIBERO-Plus: A Progressive Robustness Benchmark for Visual-Language-Action Models](../../CVPR2026/robotics/libero-plus_a_progressive_robustness_benchmark_for_visual-language-action_models.md)

</div>

<!-- RELATED:END -->

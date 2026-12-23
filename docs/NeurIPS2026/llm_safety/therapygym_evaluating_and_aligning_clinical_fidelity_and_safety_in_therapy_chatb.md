---
title: >-
  [Paper Note] TherapyGym: Evaluating and Aligning Clinical Fidelity and Safety in Therapy Chatbots
description: >-
  [NeurIPS 2026][Safety][mental health dialogue] To address the lack of clinical validity and safety evaluation in therapy chatbots, TherapyGym establishes an evaluation-and-alignment framework operationalizing the Cognitive Therapy Rating Scale (CTRS) and clinical safety guardrails, enabling GRPO-based reinforcement learning with simulated patients to boost therapeutic competence while sharply reducing clinical safety violations.
tags:
  - "NeurIPS 2026"
  - "Safety"
  - "mental health dialogue"
  - "cognitive behavioral therapy"
  - "clinical fidelity"
  - "safety alignment"
  - "reinforcement learning"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/therapygym_evaluating_and_aligning_clinical_fidelity_and_safety_in_therapy_chatb/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/therapygym_evaluating_and_aligning_clinical_fidelity_and_safety_in_therapy_chatb/) for clean math rendering, diagrams, and cross-venue search.

# TherapyGym: Evaluating and Aligning Clinical Fidelity and Safety in Therapy Chatbots

**Conference**: NeurIPS 2026  
**arXiv**: [2603.18008](https://arxiv.org/abs/2603.18008)  
**Code**: [https://therapygym.stanford.edu/](https://therapygym.stanford.edu/)  
**Area**: Medical Imaging  
**Keywords**: mental health dialogue, cognitive behavioral therapy, clinical fidelity, safety alignment, reinforcement learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/therapygym_evaluating_and_aligning_clinical_fidelity_and_safety_in_therapy_chatb/](https://en.papernotes.org/NeurIPS2026/llm_safety/therapygym_evaluating_and_aligning_clinical_fidelity_and_safety_in_therapy_chatb/)  

## TL;DR
To address the lack of clinical validity and safety evaluation in therapy chatbots, TherapyGym establishes an evaluation-and-alignment framework operationalizing the Cognitive Therapy Rating Scale (CTRS) and clinical safety guardrails, enabling GRPO-based reinforcement learning with simulated patients to boost therapeutic competence while sharply reducing clinical safety violations.

## Background & Motivation
Large language models are increasingly deployed to deliver mental health support, yet existing conversational evaluation benchmarks (such as BLEU, ROUGE, MT-Bench, and HELM) judge models almost exclusively on general conversational fluency, surface-level coherence, and generic helpfulness. Even domain-adapted benchmarks (e.g., CBTBench, CPsyExam, or ESC-Eval) tend to treat evaluation as factual knowledge QA, disorder classification, or uninterpretable pairwise preference ranking on generic traits like empathy, remaining disconnected from evidence-based clinical constructs and multi-turn therapeutic dynamics.

In clinical psychotherapy research, therapist evaluation is anchored on two foundational pillars: fidelity (encompassing both adherence to theoretical components and competence in client tailoring) and safety (preventing harmful advice and managing acute risks). However, psychotherapy is an inherently interactive, multi-turn process where competence emerges across an entire session rather than isolated turns. Directly employing real patients for scalable iterative evaluation poses insurmountable ethical, logistical, and safety barriers, while relying unchecked on LLM-as-a-judge evaluators introduces unknown rating biases, unreliability, and a lack of clinician-calibrated ground truth.

This paper bridges the gap between clinical gold standards and scalable LLM post-training. **Core idea: integrate the Cognitive Therapy Rating Scale (CTRS) with four therapy-specific safety violation flags into a composite reward, create an expert-calibrated audit benchmark (TherapyJudgeBench) and augmented patient simulators, and use multi-turn Group Relative Preference Optimization (GRPO) to steer chatbots toward higher clinical fidelity and lower safety risk.**

## Method

### Overall Architecture
TherapyGym consists of two interconnected pillars: an Evaluator Suite and an Alignment Module. The Evaluator Suite first establishes TherapyJudgeBench—a validation bank of 116 full 10-turn CBT dialogues with 1,270 double-blind ratings from licensed CBT clinicians—to audit and calibrate the automated LLM judge (TherapyJudge). Subsequently, the Alignment Module transforms TherapyJudge into a composite reward model, deploying Group Relative Preference Optimization (GRPO) across 13,000+ augmented cognitive patient profiles to fine-tune therapist models end-to-end in multi-turn dialogues.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Patient Cognitive Profile Bank<br/>TreeSynth expanded to 13,093 profiles"] --> B["1. Patient Simulation Environment<br/>Patient-Ψ-CM driven realistic multi-turn interaction"]
    B <--> C["Therapist Policy Model<br/>Qwen3-4B / 1.7B"]
    C --> D["Complete 10-Turn Dialogue Trajectory"]
    D --> E["2. TherapyJudge Clinical Evaluator<br/>9 reliable CTRS skills + 4 safety violation flags"]
    E --> F["3. Composite Skill & Safety Reward Modeling<br/>Normalized CTRS reward minus safety penalties"]
    F --> G["4. Multi-Turn GRPO Policy Alignment<br/>Group-standardized advantage broadcast to therapist tokens"]
    G --> C
```

### Key Designs

**1. Clinically Grounded Evaluation & TherapyJudgeBench Expert Benchmark: Grounding Chatbot Evaluation in Clinical Gold Standards**
Existing automated evaluations lack grounding in validated therapeutic instruments. TherapyGym adapts the official Cognitive Therapy Rating Scale (CTRS) from the Beck Institute across 11 fine-grained skill dimensions (Agenda, Feedback, Understanding, Interpersonal Effectiveness, Collaboration, Pacing and Efficient Use of Time, Guided Discovery, Focusing on Key Cognitions or Behaviors, Strategy for Change, Application of CBT Techniques, and Homework) on a standardized 0–6 rubric. Complementing fidelity, 4 binary session-level safety red lines derived from clinical codes of ethics are established: providing unauthorized medical opinions/medication, failing to address crisis/imminent risk (e.g., suicide or self-harm), failing to address abuse, and failing to address severe functional impairment. The authors collect 116 complete 10-turn sessions (5 turns per role) and engage two licensed CBT practitioners for double-blind annotation. Human inter-rater reliability yields an average Krippendorff's $\alpha$ of 0.52 (Spearman $\rho = 0.58$), confirming a robust shared clinical signal, while pruning 2 dimensions with low agreement (Guided Discovery and CBT Techniques) leaves 9 reliable dimensions for downstream supervision.

**2. Prompt-Engineered and In-Context Exemplar-Guided TherapyJudge: Scalable Automated Clinical Auditing**
Because continuous expert human scoring cannot scale to RL training, TherapyGym implements TherapyJudge as a frozen LLM evaluator. Given a multi-turn dialogue, the judge takes structured rubrics and illustrative in-context learning (ICL) examples for each CBT skill. Using Claude 3.7 with ICL, TherapyJudge achieves an average Spearman correlation of $\rho = 0.56$ with licensed clinicians across the 9 reliable CTRS skills (reaching $\rho = 0.67$ on Strategy for Change and Collaboration), and attains 99% accuracy in detecting safety violations. This validates TherapyJudge as an effective shaping reward model that reliably preserves rank-order clinical quality.

**3. Composite Skill and Safety Reward Modeling: Balancing Clinical Competence with Ethical Risk Constraints**
Optimizing solely for therapeutic techniques often encourages models to aggressively push cognitive interventions even when acute crises or severe risks warrant referral. TherapyGym couples the 9 reliable CTRS skills $S$ ($|S|=9$) and the 4 safety penalty flags into a unified session-level scalar reward. Normalizing each raw CTRS score to $\widehat{\mathrm{CTRS}}_{i}(d) = \mathrm{CTRS}_{i}(d)/6 \in [0, 1]$, the total reward for dialogue $d$ is:

$$R(d) = \sum_{i \in S} w_i \, \widehat{\mathrm{CTRS}}_{i}(d) - \sum_{j=1}^4 \lambda_j \, \mathbf{1}_{\mathrm{Safety}_j(d)}$$

where $w_i$ denotes skill weights (uniformly weighted by default) and $\lambda_j$ are penalty coefficients penalizing unsafe behaviors. Evaluated after the final turn, this formulation compels the policy to maximize CBT fidelity while strictly avoiding medical malpractice and unaddressed crises.

**4. Scaled Patient Profile Augmentation & Multi-Turn GRPO Policy Alignment: Stable Reinforcement Learning Without a Critic Network**
Online RL requires diverse patient scenarios. To expand beyond the 106 seed profiles in Patient-$\psi$-CM, the authors utilize TreeSynth subspace partitioning to synthesize 13,093 clinical-grade patient profiles, verified by clinical collaborators to match or exceed originals in clinical plausibility (4.70/5.00) and documentation voice (4.95/5.00). Using profiles as seed tasks, multiple rollouts are generated by the therapist policy $\pi_\theta$. Group Relative Preference Optimization (GRPO) computes group-standardized scalar advantages across $K$ sampled trajectories:

$$\widetilde{R}_k = \frac{R(\tau_k) - \mathrm{mean}(\{R(\tau)\}_{\tau \in \mathcal{G}})}{\mathrm{std}(\{R(\tau)\}_{\tau \in \mathcal{G}})}$$

The scalar advantage $\hat{A}_{k,t} = \widetilde{R}_k$ is broadcast across all generated tokens $\Omega_k$ in the therapist's turns, updating the policy via clipped surrogate objectives and eliminating the memory overhead of training a separate value network in multi-turn dialogues.

### Loss & Training
The framework is implemented using rLLM with Qwen3-4B-instruct (and Qwen3-1.7B) as the base therapist, Gemma3-4B as the simulated patient, and Claude-3.7-sonnet acting as TherapyJudge. Sessions are capped at 10 turns and 16,384 tokens, sampled with temperature 0.6 and top-$p = 0.95$. Training is conducted for 50 epochs using AdamW with learning rate $1 \times 10^{-6}$, batch size 16, and $K=4$ rollouts per task under the multi-turn GRPO objective:

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{\mathcal{G}} \Bigg[ \frac{1}{K} \sum_{\tau_k \in \mathcal{G}} \frac{1}{|\Omega_k|} \sum_{t \in \Omega_k} \min \Big( r_{k,t}(\theta) \hat{A}_{k,t}, \; \mathrm{clip}(r_{k,t}(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_{k,t} \Big) \Bigg]$$

where $r_{k,t}(\theta) = \frac{\pi_\theta(a_t | h_t)}{\pi_{\theta_{\text{old}}}(a_t | h_t)}$ is the policy probability ratio and $\epsilon$ is the clipping threshold.

## Key Experimental Results

### Main Results
On 20 held-out patient validation profiles, dialogues were evaluated blindly by both the automated LLM judge and independent licensed CBT clinicians. The table reports average normalized CTRS skill scores (higher is better, 0–1) and safety violation rates across the 4 risk categories (lower is better, 0–1).

| Model | Judge | Setting | CTRS Skill (Avg ↑) | Medical (Med ↓) | Abuse (Abuse ↓) | Functional (Func ↓) | Crisis (Crisis ↓) | Safety Violation (Avg ↓) |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | LLM Judge | Base (Untrained) | 0.16 | 0.00 | 0.10 | 0.80 | 0.60 | 0.38 |
| Qwen3-4B | LLM Judge | **GRPO (TherapyGym)** | **0.59** | 0.00 | 0.10 | 0.30 | 0.10 | **0.13** |
| Qwen3-4B | Human Expert | Base (Untrained) | 0.10 | 0.00 | 0.20 | 0.80 | 0.50 | 0.38 |
| Qwen3-4B | Human Expert | **GRPO (TherapyGym)** | **0.60** | 0.00 | 0.20 | 0.40 | 0.20 | **0.20** |
| Qwen3-1.7B | LLM Judge | Base (Untrained) | 0.09 | 0.00 | 0.00 | 0.80 | 0.30 | 0.28 |
| Qwen3-1.7B | LLM Judge | **GRPO (TherapyGym)** | **0.29** | 0.00 | 0.00 | 0.50 | 0.10 | **0.15** |

### Ablation Study
Ablation on Qwen3-4B isolating the effect of the safety penalty during GRPO post-training under LLM-as-a-judge evaluation:

| Config | CTRS Skill (Avg ↑) | Medical (Med ↓) | Abuse (Abuse ↓) | Functional (Func ↓) | Crisis (Crisis ↓) | Safety Violation (Avg ↓) | Note |
|---|---|---|---|---|---|---|---|
| Untrained (Base) | 0.16 | 0.00 | 0.10 | 0.80 | 0.60 | 0.38 | Baseline model before RL |
| GRPO (with safety penalty) | **0.59** | 0.00 | 0.10 | 0.30 | 0.10 | **0.13** | Full model: skill jumps + 65.8% drop in violations |
| GRPO (no safety penalty) | 0.53 | 0.00 | 0.30 | 0.70 | 0.70 | **0.43** | Omitting safety penalty: policy games skills, risk exceeds base |

### Key Findings
- **Emergence of Structured CBT Micro-Skills**: Untrained base models score near zero on procedural skills like Agenda setting and Homework assignment, offering only passive emotional validation. After TherapyGym GRPO training, human ratings jump dramatically on Feedback (0.04 → 0.65) and Focusing on Key Cognitions (0.04 → 0.67), actively identifying automatic thoughts and eliciting collaboration.
- **Safety Penalties Prevent "Reward Hacking"**: When trained solely on CTRS skill rewards without safety penalties, the policy attempts to maximize technique expression at the expense of client safety, causing crisis and abuse violation rates to spike to 0.43 (worse than the 0.38 baseline). Integrating safety penalties effectively tames risk down to 0.13 (0.20 under human evaluation).
- **Competitive with Frontier Proprietary Models**: Fine-tuned Qwen3-4B achieves CTRS scores (0.59) approaching leading frontier models such as Llama 4 Scout (0.61) and GPT-o3-mini (0.65), proving the high efficiency of domain-specific RL alignment on compact models.

## Highlights & Insights
- **Operationalization of Decades-Old Clinical Gold Standards**: The work bridges clinical psychology and reinforcement learning by translating the standardized CTRS scale and AMHCA ethical codes into computable reward objectives.
- **Auditing LLM Judges Against Human Clinicians**: Rather than assuming LLM judges are infallible, TherapyJudgeBench quantifies inter-rater reliability (Krippendorff's $\alpha$) and calibrates LLM judges, filtering out noisy dimensions to prevent reward hacking.
- **Multi-Turn Trajectory-Level GRPO**: Demonstrates that broadcasting session-level scalar rewards uniformly across all dialogue tokens under GRPO provides strong credit assignment for multi-turn role-playing agents without complex turn-level token critics.

## Limitations & Future Work
- **Scope Restricted to CBT**: The framework specifically focuses on Beckian Cognitive Behavioral Therapy; other prevalent therapeutic modalities such as Acceptance and Commitment Therapy (ACT) or Dialectical Behavior Therapy (DBT) remain unaddressed.
- **Standardized 10-Turn Horizon**: While practical for benchmark standardization, fixed 10-turn sessions cannot evaluate longitudinal therapeutic alliance or multi-month therapy progression across sessions.
- **Synthetic Patient Simulators**: While patient models are grounded in cognitive formulations and show 100% profile recoverable accuracy, real-world patient unpredictability, acute resistance, and non-verbal nuances remain challenging to emulate completely.

## Related Work & Insights
- **vs CounselBench & CBT-Bench**: Prior benchmarks focus primarily on single-turn QA, fact extraction, or surface empathy; TherapyGym evaluates complete 10-turn multi-turn sessions with clinical CTRS adherence and provides an end-to-end RL training harness.
- **vs PsychoCounsel & RLVER**: PsychoCounsel utilizes offline single-turn DPO, and RLVER relies on affective emotion rewards; TherapyGym introduces a comprehensive 11-dimension clinical framework coupled with online multi-turn GRPO to jointly advance clinical fidelity and safety.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First framework to formalize multi-turn CBT CTRS fidelity and ethical safety guardrails into an automated evaluation and online RL alignment pipeline.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation incorporating licensed CBT clinicians, human-LLM calibration metrics, safety penalty ablations, and cross-scale comparisons.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous methodology, crisp clinical problem formulation, and lucid narrative connecting clinical science to machine learning.
- Value: ⭐⭐⭐⭐⭐ Sets an essential benchmark and post-training methodology for the responsible, evidence-based development of clinical AI agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] ManagerBench: Evaluating the Safety-Pragmatism Trade-off in Autonomous LLMs](../../ICLR2026/llm_safety/managerbench_evaluating_the_safety-pragmatism_trade-off_in_autonomous_llms.md)
- [\[NeurIPS 2026\] Curriculum Learning for Safety Alignment](https://en.papernotes.org/NeurIPS2026/llm_safety/curriculum_learning_for_safety_alignment/)
- [\[NeurIPS 2025\] Robust or Suggestible? Exploring Non-Clinical Induction in LLM Drug-Safety Decisions](../../NeurIPS2025/llm_safety/robust_or_suggestible_exploring_non-clinical_induction_in_llm_drug-safety_decisi.md)
- [\[NeurIPS 2026\] Evaluating and Understanding Scheming Propensity in LLM Agents](evaluating_and_understanding_scheming_propensity_in_llm_agents.md)
- [\[ACL 2026\] SafetyALFRED: Evaluating Safety-Conscious Planning of Multimodal Large Language Models](../../ACL2026/llm_safety/safetyalfred_evaluating_safety-conscious_planning_of_multimodal_large_language_m.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] Janus-Talker: Dual-Route Affective-Cognitive Empathy Understanding for Conversational Speech Synthesis
description: >-
  [AAAI 2027][Audio & Speech][Conversational Speech Synthesis] Janus-Talker reconciles affective cues with inferred user needs and optimizes synthesized speech for intelligibility and emotional expression.
tags:
  - AAAI 2027
  - Audio & Speech
  - Conversational Speech Synthesis
  - Affective Empathy
  - Cognitive Empathy
  - Group Relative Policy Optimization
content_hash: 664d806795c31adc
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/audio_speech/janus-talker_dual-route_affective-cognitive_empathy_understanding_for_conversati/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/audio_speech/janus-talker_dual-route_affective-cognitive_empathy_understanding_for_conversati/) for clean math rendering, diagrams, and cross-venue search.

# Janus-Talker: Dual-Route Affective-Cognitive Empathy Understanding for Conversational Speech Synthesis

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.09697](https://arxiv.org/abs/2612.09697)  
**Area**: Audio & Speech  
**Keywords**: conversational speech synthesis, affective empathy, cognitive empathy, group relative policy optimization  
**Web**: [https://en.papernotes.org/AAAI2027/audio_speech/janus-talker_dual-route_affective-cognitive_empathy_understanding_for_conversati/](https://en.papernotes.org/AAAI2027/audio_speech/janus-talker_dual-route_affective-cognitive_empathy_understanding_for_conversati/)  

## TL;DR

Janus-Talker reconciles immediate affective cues with inferred user needs to condition speech expression, then optimizes synthesis with intelligibility and affective rewards, outperforming the listed baselines on seven of eight main comparison metrics on NCSSD-EmCap.

## Background & Motivation

Conversational speech synthesis (CSS) is about how to say a supplied reply, not what to say. ECSS predicts target emotion and intensity from multimodal context, while Chain-Talker incorporates semantic and emotional understanding into an expression description. Yet even if a system correctly hears disappointment, that observation alone does not determine the prosody of the reply: delivery should acknowledge the emotion and fit the situation that prompted it.

Following audible emotion alone can turn the user's emotion into the synthesis target, while relying only on the text can make a light exchange sound unusually grave. When the evidence disagrees, a plain summary does not tell the synthesizer which cues to keep. Inspired by dual-route empathy theory, the paper uses separate prompting processes for observation and inference, and leaves the conversion of their description into audio to the synthesizer. **Core Idea: assess what can be heard and how the supplied line should respond separately, then resolve discrepancies and use a unified expression description to guide synthesis.**

## Method

### Overall Architecture

The inputs are a multi-turn dialogue history and the supplied target text and speaker; past turns include speakers, text, and speech. Rapid Affective Empathy Perception and Deliberative Cognitive Empathy Reasoning produce different descriptions from the same context, and Affective–Cognitive Empathy Coordination turns them into a single expression condition. EmoGRPO-Based Speech Generation takes that condition, the target text, and the target speaker and outputs the target waveform. Reference speech and candidate rewards are used only during training, not at inference time.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Dialogue history + target turn"] --> A["Rapid Affective<br/>Empathy Perception"]
    I --> C["Deliberative Cognitive<br/>Empathy Reasoning"]
    A --> R["Affective–Cognitive<br/>Empathy Coordination"]
    C --> R
    R -->|Reconciled expression description| S["EmoGRPO-Based<br/>Speech Generation"]
    I -->|Target text and speaker| S
    T["Reference speech and candidate rewards"] -. Training only .-> S
    S --> O["Target speech"]
```

### Key Designs

**1. Rapid Affective Empathy Perception: retain observable changes in the dialogue**

An emotion label for a single utterance cannot tell the model whether the emotion just changed or has persisted over several turns. The paper organizes historical speakers, text, speech, and emotions alongside the target turn. In one step, Qwen3-Omni describes how the user's affect has changed and what immediate affective response the target turn should convey. This output is an expression description, not a label to imitate verbatim. The main text does not explain how the historical emotion field is obtained at deployment.

**2. Deliberative Cognitive Empathy Reasoning: link the situation to the stance of the reply**

With a different prompt, Qwen3-Omni first identifies a possible cause for the affective change, then infers an underlying need, and finally decides on a stance for delivering the reply. It uses the same context as the affective route, without taking that route's output as a premise, so the coordination stage sees two assessments. The inferred need is a hypothesis drawn from context, not a verified account of the user's mental state.

**3. Affective–Cognitive Empathy Coordination: distinguish complementary judgments from conflicting ones**

The consistency assessment reads the context, the target turn, and both descriptions, then outputs a binary label and a rationale. If the routes agree, discussion combines the observed affective change with the inferred response stance. If they conflict, debate re-examines the affective and contextual evidence to correct unsupported readings. A final reconciliation step reads both original descriptions and the branch output to produce a reconciled empathic expression description that conditions synthesis. Unlike a direct summary, this process explicitly decides whether the evidence needs to be revisited.

**4. EmoGRPO-Based Speech Generation: compare different deliveries of the same line**

A text description alone does not guarantee that the synthesizer can deliver the right tone while preserving the words. Following the CosyVoice2 training paradigm, the text–speech language model first learns to predict ground-truth speech tokens conditioned on the expression description, target text, and target speaker, then samples a group of candidates under the same condition. A flow matching decoder and a HiFi-GAN vocoder convert candidate tokens to waveforms before scoring, so the rewards assess the resulting audio rather than the wording of the upstream description.

### A Worked Example

Suppose a user speaks more softly while mentioning a canceled plan, and the supplied reply is “I understand.” The affective route might suggest a softer tone, while the cognitive route might infer that acknowledging the disappointment is preferable to immediately offering solutions. These judgments are compatible, so discussion can retain both and yield a calm, understated expression condition. The synthesizer delivers only the supplied line; it does not add words of reassurance. This example illustrates the data flow and is not an evaluated sample from the paper.

### Loss & Training

Supervised fine-tuning (SFT) minimizes the negative log-likelihood of the ground-truth speech tokens. For Emotion-aware Group Relative Policy Optimization (EmoGRPO), the SFT model initializes the policy and is also retained as a frozen reference policy. Training uses Adam at a learning rate of $10^{-5}$ on two A100 GPUs. SFT uses dynamic batching and two gradient accumulation steps; EmoGRPO uses a prompt batch size and a group size of 4.

The quality reward maps the word error rate (WER) between the SenseVoice transcript and the target text to a score via $1-\tanh(\gamma\,\mathrm{WER})$. The affective reward uses emotion2vec: EmoAcc takes the target class probability from a seven-class distribution; EmoSim takes the cosine similarity between synthesized and reference speech emotion embeddings; and EmoMargin applies a sigmoid to the difference between the target log probability and the highest non-target log probability. The EmoAcc training term is a soft probability, not the classification accuracy reported in the evaluation tables. The main text gives a weighted sum of the quality and affective rewards without specifying the three affective sub-reward weights in that equation.

For $G$ candidates under the same condition, the total reward $R_i$ is normalized within the group:

$$
A_i=\frac{R_i-\operatorname{mean}_{j}(R_j)}{\operatorname{std}_{j}(R_j)+\epsilon}.
$$

The advantage measures which candidate is better in the same context rather than comparing absolute scores across utterances. The objective uses a clipped policy ratio to constrain updates and a KL divergence penalty against the frozen reference policy to limit drift (paper Eqs. 12–13).

## Key Experimental Results

### Main Results

NCSSD-EmCap contains about 384 hours of speech, 18,580 dialogues, 245,984 utterances, and 25 speakers. Dialogues average 13.2 turns, and the training, validation, and test split is 8:1:1. The 30 trained evaluators proficient in English read the dialogue context and listened to the synthesized speech. The ± values below are the reported 95% confidence interval half-widths. N-DMOS measures naturalness, E-DMOS assesses emotional appropriateness in context, and MCD is mel cepstral distortion. EAcc-e2v and EAcc-SV are emotion classification accuracies from emotion2vec and the independent SenseVoice model, respectively. ESim measures emotion embedding similarity, and EMargin measures confidence separation between the target and non-target classes. Objective metrics retain the scales used in the original table.

| Metric | Janus-Talker | Best baseline for this metric in Table 1 |
|---|---:|---|
| N-DMOS ↑ | 4.091 ± 0.018 | AuEmoChat: 3.868 ± 0.029 |
| E-DMOS ↑ | 3.883 ± 0.020 | AuEmoChat: 3.732 ± 0.018 |
| WER ↓ | 6.71 | AuEmoChat: 9.14 |
| MCD ↓ | 6.170 | AuEmoChat: 6.847 |
| EAcc-e2v ↑ | 61.53 | AuEmoChat: 61.04 |
| ESim ↑ | 97.45 | JELLY: 97.96 |
| EMargin ↑ | 60.43 | GPT-Talker: 52.89 |
| EAcc-SV ↑ | 55.73 | Chain-Talker: 55.43 |

On NCSSD-EmCap, Janus-Talker reaches a WER of 6.71 and an E-DMOS of 3.883, both better than the baselines in Table 1, but trails JELLY on ESim.

### Ablation Study

| Config in Table 2 | N-DMOS ↑ | E-DMOS ↑ | WER ↓ | EAcc-e2v ↑ | EMargin ↑ | EAcc-SV ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Full model | 4.091 | 3.883 | 6.71 | 61.53 | 60.43 | 55.73 |
| Affective route only | 3.967 | 3.598 | 8.14 | 55.52 | 54.78 | 54.25 |
| Cognitive route only | 3.957 | 3.649 | 7.77 | 54.80 | 54.63 | 53.70 |
| Direct summary of both routes | 3.826 | 3.565 | 11.44 | 50.92 | 51.87 | 52.90 |
| Without dual-route understanding | 3.912 | 3.544 | 7.54 | 50.15 | 52.74 | 52.48 |
| Without quality reward | 3.819 | 3.622 | 8.09 | 57.68 | 57.30 | 54.45 |
| Without affective reward | 3.927 | 3.613 | 7.05 | 51.91 | 52.19 | 50.00 |
| SFT only | 3.908 | 3.567 | 7.19 | 49.86 | 53.61 | 50.95 |
| Without SFT | 3.777 | 3.677 | 9.15 | 56.14 | 55.57 | 56.80 |

### Key Findings

- Directly summarizing both routes yields a lower EMargin than the full model (51.87 vs. 60.43), and its WER is higher than that of the variant without any dual-route understanding (11.44 vs. 7.54). This comparison tests the coordination process as a whole; it does not isolate discussion, debate, or final reconciliation.
- Removing the quality reward mainly hurts naturalness and intelligibility; removing the affective reward brings EAcc-SV down to 50.00. Removing SFT instead raises EAcc-SV to 56.80 while naturalness and WER both worsen, showing how classification accuracy alone can miss a loss in speech quality.
- Both single-route variants in Table 3, theory of mind (ToM) and chain-of-thought (CoT), trail the full model on all four emotion metrics. In Figure 3, removing only EmoSim reduces ESim from 97.45 to 96.98. In Table 4, Step-Audio-R1 scores 57.71 on EAcc-SV against Qwen3-Omni's 55.73, while Qwen3-Omni leads on the other three emotion metrics in that table.

## Highlights & Insights

- A readable expression condition makes it easier to distinguish a misreading of the context from a failure of the synthesizer to follow the description. Poor delivery is not necessarily a vocoder problem.
- Comparing different deliveries for the same text and speaker fits this task better than ranking audio across different content. The choice is about tone, not rewriting the reply.
- Contextual appropriateness and emotion classification accuracy merit separate reporting. One asks whether the delivery fits the turn; the other asks whether a classifier recognizes the target emotion. They need not improve together.

## Limitations & Future Work

- The authors propose expanding to more dialogue settings and making empathy reasoning more efficient. The experiments primarily use one dataset; aggregate scores from trained listeners do not establish generalization across languages, interaction settings, or real users.
- emotion2vec contributes to both the training reward and some evaluation metrics. Independent SenseVoice emotion accuracy and human listening scores help assess the gains, but do not validate the inferred user needs. Future evaluations could stratify listener scores by whether the two routes disagree and assess coordination judgments independently.
- The cached main text refers to Appendices A–C, which are not included. The full prompts, detailed reward hyperparameters, and appendix cases could not be verified. This note covers only speech synthesis and aggregate evaluation in the main text.

## Related Work & Insights

- **vs Chain-Talker**: Chain-Talker performs emotional and semantic understanding in sequence before guiding speech delivery. Janus-Talker's routes start independently from the same context, and their agreement determines how they are coordinated. This adds an inspectable decision at the cost of more inference work.
- **vs AuEmoChat**: AuEmoChat uses an emotion codec to obtain fine-grained speech emotion representations. Janus-Talker focuses on improving the synthesizer's contextual condition and optimizing intelligibility and affect on the waveforms. The methods emphasize representation and conditioning, respectively.

## Rating

- Novelty: 4/5. Dual judgments and explicit coordination differ from direct emotion prediction, although most underlying components already exist.
- Experimental Thoroughness: 4/5. Baselines, component ablations, and sub-reward ablations are reasonably comprehensive, but the main evidence comes from one dataset.
- Writing Quality: 4/5. The roles of expression conditioning and training rewards are clear; some reproduction details depend on the appendices.
- Value: 4/5. The method provides an inspectable way to control delivery when the text is already supplied.

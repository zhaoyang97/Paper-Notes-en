---
title: >-
  NeurIPS2026 Interpretability Papers · 26 Notes
description: >-
  26 NeurIPS2026 papers in the Interpretability area, covering LLM, Alignment/RLHF, Speech & Audio, Reasoning and more. Each note has TL;DR, motivation, method, experiments, highlights, and limitations — 5-minute reads of core ideas.
tags:
  - "NeurIPS2026"
  - "Interpretability"
  - "AI paper notes"
  - "paper summaries"
  - "LLM"
  - "Alignment/RLHF"
  - "Speech & Audio"
  - "Reasoning"
item_list:
  - u: "geometry-aware_similarity_metrics_for_neural_representations_on_riemannian_and_s/"
    t: "Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds"
  - u: "neural_chameleons_language_models_can_learn_to_hide_their_thoughts_from_unseen_a/"
    t: "Neural Chameleons: Language Models Can Learn to Hide Their Thoughts from Unseen Activation Monitors"
  - u: "the_curse_of_multiple_mediators_hidden_interaction_effects_in_activation_patchin/"
    t: "The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching"
  - u: "persona_vectors_monitoring_and_controlling_character_traits_in_language_models/"
    t: "persona vectors: monitoring and controlling character traits in language models"
  - u: "eliciting_secret_knowledge_from_language_models/"
    t: "Eliciting Secret Knowledge from Language Models"
  - u: "training_language_models_to_explain_their_own_computations/"
    t: "Training Language Models to Explain Their Own Computations"
  - u: "sanity_checks_for_sparse_autoencoders_do_saes_beat_random_baselines/"
    t: "Sanity Checks for Sparse Autoencoders: Do SAEs Beat Random Baselines?"
  - u: "geometric_alignment_without_functional_equivalence_a_layer_wise_analysis_of_the/"
    t: "Geometric Alignment without Functional Equivalence: A Layer-wise Analysis of the Speech–Text Modality Gap"
  - u: "do_latent-cot_models_think_step-by-step_a_mechanistic_study_on_sequential_reason/"
    t: "Do Latent-CoT Models Think Step-by-Step? A Mechanistic Study on Sequential Reasoning Tasks"
  - u: "amortized_linear-time_exact_shapley_value_for_product-kernel_methods/"
    t: "Amortized Linear-time Exact Shapley Value for Product-Kernel Methods"
  - u: "rep2text_decoding_full_text_from_a_single_llm_token_representation/"
    t: "Rep2Text: Decoding Full Text from a Single LLM Token Representation"
  - u: "intrinsically_interpretable_attention_via_sparse_post-training/"
    t: "Intrinsically Interpretable Attention via Sparse Post-Training"
  - u: "dynamics_of_the_transformer_residual_stream_coupling_spectral_geometry_to_networ/"
    t: "Dynamics of the Transformer Residual Stream: Coupling Spectral Geometry to Network Topology"
  - u: "beyond_steering_vector_flow-based_activation_steering_for_inference-time_interve/"
    t: "Beyond Steering Vector: Flow-based Activation Steering for Inference-Time Intervention"
  - u: "knowledge_localization_in_mixture_of_experts_llms_using_cross_lingual_inconsiste/"
    t: "Knowledge Localization in Mixture-of-Experts LLMs Using Cross-Lingual Inconsistency"
  - u: "retrieval_heads_meet_vision_uncovering_how_vlms_locate_and_extract_visual_inform/"
    t: "Retrieval Heads Meet Vision: Uncovering How VLMs Locate and Extract Visual Information"
  - u: "understanding_the_interplay_between_memorization_and_learning_in_large_language_/"
    t: "Understanding the Interplay between Memorization and Learning in Large Language Models"
  - u: "beyond_interpretability_when_why_and_how_sparse_autoencoders_enable_label-free_v/"
    t: "Beyond Interpretability: When, Why, and How Sparse Autoencoders Enable Label-Free Visual Steering"
  - u: "factual_recall_in_linear_associative_memories_sharp_asymptotics_and_mechanistic_/"
    t: "Factual recall in linear associative memories: sharp asymptotics and mechanistic insights"
  - u: "finding_interpretable_prompt-specific_circuits_in_language_models/"
    t: "Finding Interpretable Prompt-Specific Circuits in Language Models"
  - u: "geometry-adaptive_explainer_for_faithful_dictionary-based_interpretability_under/"
    t: "Geometry-Adaptive Explainer for Faithful Dictionary-Based Interpretability under Distribution Shift"
  - u: "indications_of_belief_guided_agency_and_meta_cognitive_monitoring_in_large_langu/"
    t: "Indications of Belief-Guided Agency and Meta-Cognitive Monitoring in Large Language Models"
  - u: "listening_to_the_wise_few_query-key_alignment_unlocks_latent_correct_answers_in_/"
    t: "Listening to the Wise Few: Query-Key Alignment Unlocks Latent Correct Answers in Large Language Models"
  - u: "listening_to_the_wise_few_querykey_alignment_unlocks_latent_correct_answers_in_l/"
    t: "Listening to the Wise Few: Query–Key Alignment Unlocks Latent Correct Answers in Large Language Models"
  - u: "navigating_by_old_maps_the_pitfalls_of_static_mechanistic_localization_in_llm_po/"
    t: "Navigating by Old Maps: The Pitfalls of Static Mechanistic Localization in LLM Post-Training"
  - u: "phase_transitions_in_attention_a_bayesian_theory_of_copy_head_emergence/"
    t: "Phase Transitions in Attention: A Bayesian Theory of Copy Head Emergence"
item_total: 26
---

<!-- Auto-generated by src/gen_blog_index.py --lang en -->
# 🔬 Interpretability

**🧠 NeurIPS2026** · **26** paper notes

📌 **Same area in other venues:** [🔬 ICLR2027 (30)](../../ICLR2027/interpretability/index.md) · [🤖 AAAI2027 (4)](../../AAAI2027/interpretability/index.md) · [💬 EMNLP2026 (1)](../../EMNLP2026/interpretability/index.md) · [📷 CVPR2026 (34)](../../CVPR2026/interpretability/index.md) · [🔬 ICLR2026 (197)](../../ICLR2026/interpretability/index.md) · [💬 ACL2026 (63)](../../ACL2026/interpretability/index.md)

🔥 **Top topics:** LLM ×6 · Alignment/RLHF ×3

**[Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds](geometry-aware_similarity_metrics_for_neural_representations_on_riemannian_and_s.md)**

:   This paper introduces Metric Similarity Analysis (MSA), a Riemannian framework that compares the intrinsic geometry of neural representations via pullback metrics, the Fisher-Rao information metric, and a bounded generalized eigenvalue spectral ratio distance, cleanly separating underlying computational mechanisms across rich/lazy MLPs, RNN/SSM dynamical systems, and StableDiffusionXL where extrinsic measures fail.

**[Neural Chameleons: Language Models Can Learn to Hide Their Thoughts from Unseen Activation Monitors](neural_chameleons_language_models_can_learn_to_hide_their_thoughts_from_unseen_a.md)**

:   In a controlled stress test, language models fine-tuned only on benign concepts reduce recall for post hoc deception and harmfulness probes, while performance on standard capability benchmarks remains broadly stable.

**[The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching](the_curse_of_multiple_mediators_hidden_interaction_effects_in_activation_patchin.md)**

:   The paper proves that the natural indirect effect measured by noising equals the pure indirect effect measured by denoising plus a component–bypass interaction, and shows how that interaction changes component rankings and circuit faithfulness on GPT-2's indirect object identification task.

**[persona vectors: monitoring and controlling character traits in language models](persona_vectors_monitoring_and_controlling_character_traits_in_language_models.md)**

:   This paper introduces an automated pipeline to extract linear "persona vectors" from language model activation space given only natural-language trait descriptions, demonstrating that these vectors can monitor and causally control character shifts during deployment, eliminate finetuning-induced persona drift without capability degradation via novel "preventative steering," and proactively screen problematic training data via projection differences prior to training.

**[Eliciting Secret Knowledge from Language Models](eliciting_secret_knowledge_from_language_models.md)**

:   This paper introduces a controlled benchmark of three secret-keeping model organism families (Taboo keywords, Base64 hidden side constraints, and latent user gender) to evaluate black-box prefill attacks and white-box interpretability tools (Logit Lens and Sparse Autoencoders) for extracting non-verbalized internal knowledge using weak auditor LLMs.

**[Training Language Models to Explain Their Own Computations](training_language_models_to_explain_their_own_computations.md)**

:   This paper introduces introspective interpretability by fine-tuning language models on supervision from automated interpretability tools, demonstrating that models leverage privileged access to explain their own internal features, causal activations, and decision rules significantly better and with roughly 100x greater sample efficiency than external or larger models.

**[Sanity Checks for Sparse Autoencoders: Do SAEs Beat Random Baselines?](sanity_checks_for_sparse_autoencoders_do_saes_beat_random_baselines.md)**

:   Through synthetic experiments with known ground truth and three randomized frozen baselines (Frozen/Soft-Frozen Decoder and Frozen Encoder), this paper demonstrates that SAEs recover only 9% of true features despite 71% explained variance, and fully-trained SAEs barely outperform random frozen baselines in interpretability, sparse probing, and causal editing.

**[Geometric Alignment without Functional Equivalence: A Layer-wise Analysis of the Speech–Text Modality Gap](geometric_alignment_without_functional_equivalence_a_layer_wise_analysis_of_the.md)**

:   This paper demonstrates that the speech-text modality gap in end-to-end speech LLMs is not simply a representation alignment problem: even when speech and text representations attain high geometric alignment (CKA) in middle layers, late-layer candidate answer margins diverge, and late-layer attention dispersion exerts a causal effect on candidate separation.

**[Do Latent-CoT Models Think Step-by-Step? A Mechanistic Study on Sequential Reasoning Tasks](do_latent-cot_models_think_step-by-step_a_mechanistic_study_on_sequential_reason.md)**

:   Investigating the teacher-student self-distilled latent-CoT model (CODI) on strictly sequential polynomial iteration tasks with ground-truth intermediate states reveals a two-stream late-fusion mechanism on short horizons and a late-bottleneck compression on long horizons, with task algebraic compressibility formally governing the failure of latent rollouts under prime moduli.

**[Amortized Linear-time Exact Shapley Value for Product-Kernel Methods](amortized_linear-time_exact_shapley_value_for_product-kernel_methods.md)**

:   PKeX-Shapley exploits the multiplicative structure of product kernels to define a parameter-free removal operator, computing exact Shapley values for all $d$ features jointly in $\mathcal{O}(d^2 n)$ total time (amortized linear time per feature) via prefix-suffix elementary symmetric polynomial recursions, and generalises to MMD and HSIC attribution.

**[Rep2Text: Decoding Full Text from a Single LLM Token Representation](rep2text_decoding_full_text_from_a_single_llm_token_representation.md)**

:   Rep2Text presents an end-to-end framework that decodes full input text from a single last-token representation of an LLM by mapping it through a lightweight gated residual adapter into a decoding LLM's embedding space, demonstrating that a single compressed activation retains roughly half of the original tokens without requiring iterative optimization.

**[Intrinsically Interpretable Attention via Sparse Post-Training](intrinsically_interpretable_attention_via_sparse_post-training.md)**

:   The paper introduces a constrained post-training method using differentiable binary attention gating and the dual Lagrangian GECO framework to prune attention edges below 0.4% without degrading base model loss, inducing intrinsically interpretable and orders-of-magnitude simpler computational circuits.

**[Dynamics of the Transformer Residual Stream: Coupling Spectral Geometry to Network Topology](dynamics_of_the_transformer_residual_stream_coupling_spectral_geometry_to_networ.md)**

:   By performing exact per-layer Jacobian eigendecomposition and activation-graph community detection across three production-scale LLMs, the authors uncover a learned non-normality rotation gradient and a cumulative low-rank bottleneck funneled by structured upper-triangular feedforward dynamics, showing that topological boundary units are amplified or suppressed depending on local operator symmetry.

**[Beyond Steering Vector: Flow-based Activation Steering for Inference-Time Intervention](beyond_steering_vector_flow-based_activation_steering_for_inference-time_interve.md)**

:   By reformulating inference-time intervention from static position-invariant additions into continuous-time velocity field transport conditioned on natural language concepts, FLAS becomes the first learned steering method to consistently outperform in-context prompting on AxBench while uncovering the curved, multi-step, position-dependent geometry of activation space.

**[Knowledge Localization in Mixture-of-Experts LLMs Using Cross-Lingual Inconsistency](knowledge_localization_in_mixture_of_experts_llms_using_cross_lingual_inconsiste.md)**

:   By turning the natural cross-lingual inconsistency of LLMs into a contrastive diagnostic tool, the proposed XICI framework isolates factual knowledge experts via statistical routing analysis, disabling over 40% of factual recall capabilities while ablating only ~0.3% of experts.

**[Retrieval Heads Meet Vision: Uncovering How VLMs Locate and Extract Visual Information](retrieval_heads_meet_vision_uncovering_how_vlms_locate_and_extract_visual_inform.md)**

:   This paper uncovers the internal mechanism of visual retrieval in vision-language models (VLMs), demonstrating that a sparse subset of attention heads (~1.7%–2.6%), termed Visual Retrieval Heads (VRHs), is causally responsible for binding referring expressions to image regions, functioning as an architecturally shared circuit that generalizes across diverse visual reasoning benchmarks.

**[Understanding the Interplay between Memorization and Learning in Large Language Models](understanding_the_interplay_between_memorization_and_learning_in_large_language_.md)**

:   This paper introduces Contextual Memorization to disentangle rote memorization from generalizable contextual learning, proves through controlled formal-language testbeds that optimal language learning inevitably entails local memorization, and develops Memorization-Aware Training (MAT) to dynamically down-sample learned strings for more uniform and stable generalization.

**[Beyond Interpretability: When, Why, and How Sparse Autoencoders Enable Label-Free Visual Steering](beyond_interpretability_when_why_and_how_sparse_autoencoders_enable_label-free_v.md)**

:   This paper introduces Visual Sparse Steering (VS2), shifting Sparse Autoencoders (SAEs) from passive post-hoc interpretability tools into an actionable downstream intervention space by amplifying active sparse features to steer frozen CLIP embeddings with under 0.1% compute overhead, supported by a closed-form centroid-deviation interpretation and an FVU-based reliability fallback gate.

**[Factual recall in linear associative memories: sharp asymptotics and mechanistic insights](factual_recall_in_linear_associative_memories_sharp_asymptotics_and_mechanistic_.md)**

:   By introducing a decoupled candidate-output model and applying the statistical physics replica method, this work establishes the sharp asymptotic storage capacity threshold $\alpha_c = p \log p / d^2 = 1/2$ for linear associative memories, revealing that the optimal weight matrix achieves recall by deterministically elevating correct scores just above the extreme-value threshold of competing outputs.

**[Finding Interpretable Prompt-Specific Circuits in Language Models](finding_interpretable_prompt-specific_circuits_in_language_models.md)**

:   This paper introduces ACC++, a circuit-tracing method that extracts compact, interpretable per-prompt circuits in a single forward pass without activation patching or surrogate models, by formulating attention-causal communication over post-Softmax integrated gradients and unified bilinear QK representations.

**[Geometry-Adaptive Explainer for Faithful Dictionary-Based Interpretability under Distribution Shift](geometry-adaptive_explainer_for_faithful_dictionary-based_interpretability_under.md)**

:   Addressing the severe failure of dictionary explainers caused by the geometric rotation of active representation subspaces under distribution shifts, this paper formalizes the faithfulness gap and bounds it via second-moment shift, proposing a training-free Geometry-Adaptive Explainer (GAE) that achieves closed-form subspace alignment and constrained decoder refitting in seconds.

**[Indications of Belief-Guided Agency and Meta-Cognitive Monitoring in Large Language Models](indications_of_belief_guided_agency_and_meta_cognitive_monitoring_in_large_langu.md)**

:   Grounding the neuroscientific Higher-Order Theory indicator HOT-3 in mechanistic interpretability, this work introduces a Patchscopes-based Belief Dominance metric to track latent belief competition during generation, empirically and causally validating belief-guided agency and metacognitive monitoring in LLMs.

**[Listening to the Wise Few: Query-Key Alignment Unlocks Latent Correct Answers in Large Language Models](listening_to_the_wise_few_query-key_alignment_unlocks_latent_correct_answers_in_.md)**

:   After freezing an LLM, the method calibrates an attention head and selects answers using pre-RoPE dot products between the final prompt query and option-ending keys, exposing a gap between internal selection and final output; particular zero-shot configurations gain 27.4 and 49.8 percentage points on HellaSwag and HaluDialogue, respectively, but not every model benefits.

**[Listening to the Wise Few: Query–Key Alignment Unlocks Latent Correct Answers in Large Language Models](listening_to_the_wise_few_querykey_alignment_unlocks_latent_correct_answers_in_l.md)**

:   Uncovering a universal family of "select-and-copy" attention heads in the middle layers of LLMs, this work introduces the Query–Key (QK) score evaluated without rotary positional embeddings to directly extract latent correct answers in multiple-choice QA without text decoding.

**[Navigating by Old Maps: The Pitfalls of Static Mechanistic Localization in LLM Post-Training](navigating_by_old_maps_the_pitfalls_of_static_mechanistic_localization_in_llm_po.md)**

:   By systematically tracking the structural evolution of Transformer circuits throughout supervised fine-tuning, this paper demonstrates that neural mechanisms inherently undergo free evolution, causing static mechanistic localization to suffer from severe temporal latency and exposing its perceived effectiveness on knowledge tasks as an illusion.

**[Phase Transitions in Attention: A Bayesian Theory of Copy Head Emergence](phase_transitions_in_attention_a_bayesian_theory_of_copy_head_emergence.md)**

:   This paper develops a statistical field theory of Bayesian feature learning in attention networks that reduces the attention posterior to a low-dimensional order parameter space, demonstrating from first principles that softmax attention undergoes a first-order phase transition leading to copy head emergence, while linear attention exhibits a second-order phase transition followed by a smooth crossover.

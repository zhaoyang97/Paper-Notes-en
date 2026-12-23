---
title: >-
  [Paper Note] ArticulateArena: A Metric for Articulated Kinematics
description: >-
  [ICLR 2027][Robotics & Embodied AI][Articulated Objects] Proposes a representation-invariant quotient metric on Lie-algebra endpoint twists with kinetic-energy weighting, radial compactification, and motion-aware tree edit distance, alongside the ArticulateArena-20K suite.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Articulated Objects
  - Kinematic Metric
  - Screw Theory
date: 2026-12-19
content_hash: 2f2add765c88c6bb
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/articulatearena_a_metric_for_articulated_kinematics/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/articulatearena_a_metric_for_articulated_kinematics/) for clean math rendering, diagrams, and cross-venue search.

# ArticulateArena: A Metric for Articulated Kinematics

**Conference**: ICLR 2027  
**arXiv**: [2609.33931](https://arxiv.org/abs/2609.33931)  
**OpenReview**: [https://openreview.net/forum?id=uXMvBKVv3M](https://openreview.net/forum?id=uXMvBKVv3M)  
**Paper**: [Project Page](https://heyumeng.com/ArticulateArena-web/)  
**Area**: Robotics  
**Keywords**: Articulated Objects, Kinematic Metric, Screw Theory, Lie Algebra, Tree Edit Distance  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/articulatearena_a_metric_for_articulated_kinematics/](https://en.papernotes.org/ICLR2027/robotics/articulatearena_a_metric_for_articulated_kinematics/)  

## TL;DR
This paper introduces ArticulateArena, a representation-invariant metric for articulated kinematics built on a Lie-algebra endpoint-twist quotient distance, radial compactification, and motion-aware tree edit distance, together with the 19,977-object ArticulateArena-20K benchmark, resolving metric-axiom violations and singularities of per-component protocols while re-ranking eight published reconstruction and generation methods.

## Background & Motivation
Robot policy training and fast physics simulation rely heavily on interactive articulated objects represented as URDF kinematic trees of rigid links and joint constraints. Automatic articulated-object reconstruction and generation from multi-state observations, images, or static meshes (such as Ditto, PARIS, URDFormer, Articulate-Anything, Particulate, Articraft, and SPARK) has progressed rapidly. Yet whereas geometric fidelity enjoys standard measures in Chamfer distance and F-score, kinematic evaluation remains stuck on a fragmented per-component template that scores joint type, axis direction, origin, and motion limits separately in four incompatible units before collapsing them into a thresholded binary success rate.

The bottleneck is structural rather than a matter of threshold tuning. A joint's four parameters describe a single physical motion only jointly, and the same motion admits multiple equivalent parameterizations, so per-component protocols grade the encoding rather than the motion. Reversing a hinge's axis and negating its limits yields the exact same physical motion yet incurs the maximal direction-limit error of $2$; the revolute origin score divides by $\|\bm{a}_{\mathrm{pred}}\times\bm{a}_{\mathrm{gt}}\|$, becoming ill-conditioned precisely as predictions approach the ground-truth axis and undefined when axes are parallel; shifting a prismatic joint's origin along its translation line changes nothing physically yet is penalized by Euclidean distance; categorical type errors create a $0/1$ cliff between nearly welded revolute joints and fixed joints; and unbounded continuous joints cannot be scored at all. Worse, different papers report incompatible subsets of these terms, preventing cross-paper comparison.

Returning to classical screw theory, this work bypasses parameter-by-parameter comparison to measure the actual rigid-body motion induced by one-DOF joints, offering a kinematic counterpart to Chamfer distance. **Core idea: represent each one-DOF joint as an unordered pair of endpoint screw twists in the Lie algebra $\mathfrak{se}(3)$, define a provable quotient metric $E$ modulo endpoint swap, and extend it with a kinetic-energy inner product for meter-scale physical calibration, radial compactification for continuous joints, and a hyperparameter-free motion-aware tree edit distance for full kinematic trees.**

## Method

### Overall Architecture
ArticulateArena maps every one-DOF URDF joint tuple $(t, \bm{a}, \bm{o}, l)$ to a unit screw twist and an unordered pair of endpoint twists $\{\bm{z}^-, \bm{z}^+\}$ in $\mathfrak{se}(3)$. Under a chosen inner-product norm—either a geometry-free split norm or a mass-weighted kinetic-energy norm—it computes the swap-quotient distance between endpoint pairs, optionally applying radial compactification to place unbounded continuous joints on the unit sphere boundary. Finally, it lifts the single-joint metric to unrooted, unlabeled kinematic trees via an edit distance whose structural edit costs are priced directly by each joint's own motion.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Predicted & GT URDFs<br/>Shared Rest Anchor & Canonical Frame"] --> B["Endpoint-Twist Quotient Metric<br/>(t, a, o, l) → Unordered Pair {z⁻, z⁺}"]
    B --> C["Dual Inner-Product Norms<br/>Split Norm E_α or Kinetic Norm E_B"]
    C -->|Continuous Joints or Bounded Score| D["Radial Compactification<br/>tanh Map to Unit Ball → E^φ"]
    C -->|Finite Joints & Meter Reading| E["Motion-Aware Tree Edit Distance<br/>Substitute / Contract / Expand → E^tree"]
    D --> E
    E --> F["Output: Joint-Level & Object-Level Kinematic Distance"]
```

### Key Designs

**1. Endpoint-Twist Quotient Metric: Eliminating encoding redundancy across one-DOF joints**

To resolve both self-penalization under equivalent encodings and singularities at aligned axes, the method embeds joint type, axis $\bm{a}$, origin $\bm{o}$, and pitch $h$ into a single unit screw twist $\bm{\xi}=(\bm{\omega},\bm{v})\in\mathfrak{se}(3)$:

$$\bm{\xi}_{\mathrm{rev}}=(\bm{a},\;\bm{o}\times\bm{a}),\qquad \bm{\xi}_{\mathrm{pris}}=(0,\;\bm{a}),\qquad \bm{\xi}_{\mathrm{hel}}=(\bm{a},\;\bm{o}\times\bm{a}+h\,\bm{a})$$

with fixed joints collapsing to zero. Multiplying by the limit interval $[l^-, l^+]$ yields the unordered endpoint-twist pair $\{\bm{z}^-, \bm{z}^+\}=\{l^-\bm{\xi}, l^+\bm{\xi}\}$. Because predicted and ground-truth assets share the stored rest-pose anchor $g_0$, shifting the joint coordinate is not a free gauge, leaving simultaneous axis reversal and limit negation as the sole remaining symmetry—which simply swaps the two endpoints. Taking the quotient of $\mathfrak{se}(3)\times\mathfrak{se}(3)$ by this $\mathbb{Z}_2$ swap gives the joint distance:

$$E(J_1, J_2) = \min\Big\{\|\bm{z}_1^- - \bm{z}_2^-\|^2 + \|\bm{z}_1^+ - \bm{z}_2^+\|^2,\;\; \|\bm{z}_1^- - \bm{z}_2^+\|^2 + \|\bm{z}_1^+ - \bm{z}_2^-\|^2\Big\}^{1/2}$$

Because $\mathbb{Z}_2$ acts by isometries, $E$ strictly satisfies all metric axioms (Theorem B.1), is invariant to screw-orientation reversal and prismatic-origin shifts, uniquely identifies finite non-fixed joints up to orientation, and is equivalent up to universal constants $[\frac{1}{\sqrt{6}}, \frac{1}{\sqrt{2}}]$ to the $L^2$ trajectory discrepancy $D_{\mathrm{path}}$ along the entire linearized motion segment (Theorem B.17). When differentiability at swap ties is needed for training losses, the hard minimum can be replaced by swap-invariant symmetric moments $\bm{s}=\bm{z}^-+\bm{z}^+$ and $D=(\bm{z}^--\bm{z}^+)(\bm{z}^--\bm{z}^+)^\top$, or an annealed soft-min surrogate.

**2. Dual Inner-Product Norms: Balancing geometry-free comparison with meter-scale physical calibration**

In $\mathfrak{se}(3)$, rotational twist differences $\Delta\bm{\omega}$ (radians) and translational differences $\Delta\bm{v}$ (meters) carry different units. The framework supports two positive-definite inner products. The first is the dimensionless split norm, which trades off rotation and translation via a global inverse-length parameter $\alpha$ (default $\alpha=1$):

$$\|\Delta\bm{z}\|_\alpha^2 = \|\Delta\bm{\omega}\|^2 + \alpha^2\|\Delta\bm{v}\|^2$$

The resulting $E_\alpha$ requires no link meshes and compares every joint uniformly, but it implicitly assumes all moving links share a single characteristic radius $1/\alpha$, charging a $5^\circ$ axis error identically on a $1\text{ m}$ door and a $2\text{ cm}$ knob.

To reflect actual physical displacement, the kinetic-energy norm weights twist errors using the ground-truth child link's mass $m$, center of mass $\bm{c}$, and inertia tensor $I$:

$$\|\Delta\bm{z}\|_B^2 = \frac{1}{m}\,\Delta\bm{\omega}^\top I\,\Delta\bm{\omega} + \|\Delta\bm{v} + \Delta\bm{\omega}\times\bm{c}\|^2$$

Theorem B.15 proves that $E_B$ is measured in meters and equals the RMS linearized material-point displacement of the child link, naturally penalizing the door fifty times more than the knob. Since the ground-truth body $B$ is fixed prior to seeing any prediction, $E_B$ remains a true per-joint metric and is strictly scale-covariant ($E_B(s)=s\,E_B(1)$) under uniform object rescaling.

**3. Radial Compactification: Bringing unbounded continuous joints into one continuous metric space**

Continuous joints such as wheels, fans, and dials have $l^\pm=\pm\infty$, making both conventional limit errors and raw $E$ undefined. The paper introduces a radial compactification map with scale $\kappa$ (default $\kappa=\pi$) that bijectively maps $\mathfrak{se}(3)$ onto the open unit ball and evaluates the quotient distance there:

$$\phi(\bm{z}) = \tanh\!\big(\|\bm{z}\|/\kappa\big)\,\frac{\bm{z}}{\|\bm{z}\|}, \qquad E^\phi(J_1, J_2) = E\big(\{\phi(\bm{z}_1^-), \phi(\bm{z}_1^+)\},\; \{\phi(\bm{z}_2^-), \phi(\bm{z}_2^+)\}\big)$$

Continuous joints land on the closed unit ball's boundary as antipodal pairs $\{\pm\bm{\xi}/\|\bm{\xi}\|\}$, finite-range joints converge continuously to this boundary as their range grows, and fixed joints remain at the origin $\{0,0\}$. Both $E_\alpha^\phi$ and $E_B^\phi$ are bounded, dimensionless scores in $[0,2]$, with $E_B^\phi$ trading meter units for boundedness while retaining body-aware directional weighting. Setting $\kappa=\pi$ keeps all finite ground-truth joints well inside the non-saturated regime (95th-percentile radii of $0.40$ for kinetic revolute, $0.78$ for split revolute, and $0.24$ for prismatic joints).

**4. Motion-Aware Tree Edit Distance: Unifying structural and joint errors without topology hyperparameters**

Full articulated objects are multi-joint kinematic trees that admit link relabeling, base-link re-rooting, and arbitrary splitting or merging of rigid fixed parts (e.g., a handle welded to a drawer). Penalizing unmatched joints by a constant $\lambda$ introduces discontinuities at zero-motion boundaries and creates a metric dilemma: once a joint's error exceeds $2\lambda$, optimal matching leaves it unmatched so the score plateaus, whereas forcing a match breaks the triangle inequality.

Using the fixed joint $J_0=\{0,0\}$ as a canonical origin, the paper defines an edit distance over unrooted, unlabeled trees with three operations: substituting joint $J$ with $J'$ costs $E(J, J')$, while contracting an edge (merging two links) or expanding a node (inserting a new joint $J$) both cost $E(J, J_0)$:

$$E^{\mathrm{tree}}(T_1, T_2) = \inf_{\pi:\,T_1 \rightsquigarrow T_2} \sum_{o\in\pi} c(o)$$

Spurious or missing joints are thus priced purely by the motion they carry—an almost-welded extra handle costs only $\epsilon\|\bm{\xi}\|$—eliminating manual topology weights. On equivalence classes modulo node relabeling, re-rooting, and insertion/deletion of exact fixed edges, $E^{\mathrm{tree}}$ is a true metric (Theorem B.20). To compute it exactly, the algorithm contracts exact fixed edges and solves a Hungarian assignment relaxation; whenever the optimal assignment induces a tree isomorphism (certified on 91% of test predictions), it is provably exact in linear check time, and the remaining small trees are solved via realizable-matching search in milliseconds. Alongside the metric, the authors assemble **ArticulateArena-20K** (19,977 objects, 628 categories, 15 supercategories), unifying public libraries and generated assets into a verified URDF convention covering all five one-DOF joint types.

## Key Experimental Results

### Main Results
The authors re-evaluate eight published articulated reconstruction and generation methods on 200 objects sampled across all 15 supercategories and 113 categories of ArticulateArena-20K. Methods retain their native input modalities, so the comparison reflects output kinematic quality rather than common-input end-to-end performance. Entries marked $\dagger$ indicate that Articulate AnyMesh predicts no motion limits; its $E$ columns impute ground-truth limits and are excluded from bolding.

| Method | Gen (%) $\uparrow$ | TypeErr (%) $\downarrow$ | OriginErr (m) $\downarrow$ | AxisErr (rad) $\downarrow$ | LimitErr $\downarrow$ | SuccRate (%) $\uparrow$ | $E_B$ (m) $\downarrow$ | $E_\alpha^\phi$ $\downarrow$ | $E_\alpha^{\phi,\mathrm{tree}}$ $\downarrow$ |
|--------|--------------------|--------------------------|----------------------------|----------------------------|-----------------------|-------------------------|------------------------|------------------------------|---------------------------------------------|
| Articraft | 99.5 | 12.1 | 0.466 | 0.870 | 1.90 / 1.00 | **17.1** | 1.172 | 0.597 | 0.476 |
| Articulate AnyMesh† | 48.0 | 16.7 | **0.264** | 0.881 | – | 9.4 | 1.032 | 0.581 | 0.528 |
| Articulate-Anything | 98.5 | 18.3 | 0.604 | 0.629 | 2.19 / 0.91 | 15.7 | 1.702 | 0.550 | **0.392** |
| ArtLLM | 93.0 | 30.6 | 0.398 | 0.918 | 7.13 / 1.03 | 3.8 | 2.868 | 1.216 | 0.585 |
| Ditto | **100.0** | 31.5 | 0.645 | 0.819 | 1.75 / 1.05 | 5.5 | 1.365 | 0.608 | 0.552 |
| Particulate | 91.0 | **7.1** | 0.414 | **0.172** | **0.98 / 0.34** | 15.4 | **1.066** | **0.465** | 0.419 |
| SPARK | 99.5 | 18.1 | 0.530 | 0.800 | 2.36 / 1.00 | 9.5 | 1.543 | 0.687 | 0.520 |
| URDFormer | 77.0 | 37.7 | 0.735 | 1.019 | 2.07 / 0.98 | 0.0 | 1.964 | 0.726 | 0.566 |

### Ablation Study
The first table summarizes the seven canonical failure modes where per-component protocols break down while $E$ and $E^\phi$ behave correctly (Table 3). The second table reports the common-set sensitivity analysis on the 67 objects where all eight methods produce valid outputs, with 95% percentile bootstrap intervals in brackets (Table 8).

| Failure Case | Per-Component Protocol (e.g., Articulate-Anything) | Quotient Metric $E$ / $E^\phi$ |
|--------------|----------------------------------------------------|--------------------------------|
| Axis reversed, limits negated (same motion) | $e_{\mathrm{lim}}^{\mathrm{dir}} = 2$, maximal error against itself | $E = 0$, endpoints swap automatically |
| Interval shifted, same width (different motion) | $e_{\mathrm{lim}} = 0$, fails to distinguish configurations | $E > 0$, penalized relative to shared anchor |
| Near-parallel revolute axes | $e_{\mathrm{orig}}^{\mathrm{rev}}$ divides by $\|\bm{a}_{\mathrm{pred}}\times\bm{a}_{\mathrm{gt}}\|\to 0$, undefined at parallel | No denominator, shrinks continuously |
| Prismatic origin moved along part (same motion) | $e_{\mathrm{orig}}^{\mathrm{pris}} > 0$, penalizes gauge freedom | $E = 0$, origin absent from twist |
| Revolute range $[0,\epsilon]$ vs. fixed | $e_{\mathrm{type}} = 1$ for every $\epsilon > 0$ | $E = \epsilon\|\bm{\xi}\|\to 0$, continuous transition |
| Continuous joint ($l^\pm = \pm\infty$) | Motion vector $\bm{m}$ infinite, $e_{\mathrm{lim}}$ undefined | Boundary point under $\phi$, approached by finite ranges |
| Component aggregation | Hard thresholds discard magnitude, not a metric | True metric with differentiable surrogates |

| Method (67-Object Common Set) | $E_B$ (m) $\downarrow$ | $E_B^\phi$ $\downarrow$ | $E_\alpha^\phi$ $\downarrow$ | $E_\alpha^{\phi,\mathrm{tree}}$ $\downarrow$ |
|-------------------------------|------------------------|-------------------------|------------------------------|---------------------------------------------|
| Articulate-Anything | 1.096 [0.549, 2.044] | **0.412** [0.309, 0.527] | **0.458** [0.358, 0.567] | **0.303** [0.223, 0.389] |
| Particulate | 1.176 [0.870, 1.500] | 0.515 [0.409, 0.629] | 0.465 [0.373, 0.556] | 0.422 [0.335, 0.511] |
| Ditto | **0.932** [0.512, 1.644] | 0.460 [0.338, 0.590] | 0.602 [0.496, 0.717] | 0.544 [0.428, 0.665] |
| SPARK | 1.121 [0.592, 2.064] | 0.461 [0.349, 0.584] | 0.691 [0.589, 0.798] | 0.498 [0.393, 0.607] |
| Articraft | 1.217 [0.762, 1.927] | 0.564 [0.420, 0.715] | 0.702 [0.567, 0.846] | 0.539 [0.423, 0.661] |
| URDFormer | 1.409 [0.983, 2.113] | 0.567 [0.458, 0.685] | 0.730 [0.636, 0.826] | 0.557 [0.442, 0.677] |
| ArtLLM | 3.249 [2.885, 3.616] | 1.046 [0.954, 1.136] | 1.183 [1.074, 1.283] | 0.582 [0.468, 0.697] |
| Articulate AnyMesh† | 1.039 [0.548, 1.836] | 0.510 [0.360, 0.671] | 0.590 [0.450, 0.739] | 0.556 [0.436, 0.682] |

### Key Findings
- **The quotient metric induces different method rankings**: On the 200-object suite, Articraft leads in thresholded success rate (17.1%), whereas Particulate achieves the best joint-level $E_B$ (1.066 m) and $E_\alpha^\phi$ (0.465), and Articulate-Anything achieves the lowest object-level $E_\alpha^{\phi,\mathrm{tree}}$ (0.392). Ditto scores only 5.5% in success rate yet ranks third in $E_B$ (1.365 m) among limit-predicting methods, showing that thresholded protocols severely over-penalize near-miss predictions.
- **Kinetic-energy norm closely tracks true $SE(3)$ material displacement**: Across 690 perturbed joints from 60 objects spanning diverse link sizes, $E_B$ tracks true finite $SE(3)$ material-motion discrepancy $d(g_1, g_2)$ within a few percent (departing only at large swept angles with large axis errors due to linearization) and obeys exact scale covariance $E_B(s)=s\,E_B(1)$. By contrast, $E_\alpha$ scatters by over an order of magnitude at a fixed physical displacement.
- **Two endpoints capture the full linearized path without loss**: Uniformly sampling $n$ points along each linearized twist segment adds no discriminative signal—because squared discrepancy is quadratic along the segment, every $n\ge 3$ matches the $n\to\infty$ integral $D_{\mathrm{path}}$ exactly, and rank correlation with the two-endpoint metric $E_2$ is at least $0.996$ for all $n$ while costing $n/2$ times more.
- **Motion-aware tree edit costs outperform constant topology penalties**: Unlike a constant penalty $\lambda$ that jumps at fixed-joint boundaries and caps large errors at $2\lambda$, $E^{\mathrm{tree}}$ grows smoothly from zero without any tunable knob. Its Hungarian relaxation certifies the exact tree edit distance on 91% of predictions and correlates with the exact value at Kendall $\tau = 0.994$.

## Highlights & Insights
- **Unifying all five one-DOF joint types via unordered endpoint twists**: Compressing type, axis, origin, pitch, and limits into $\{\bm{z}^-, \bm{z}^+\}\subset\mathfrak{se}(3)$ eliminates axis-sign and prismatic-origin gauge ambiguities while turning fixed joints into the origin, helical joints into a continuous pitch family, and continuous joints into unit-sphere boundary points.
- **Translating Lie-algebra discrepancy into physical meters**: Inducing the inner product from the ground-truth child link's inertia moments $(m, \bm{c}, I)$ removes arbitrary rotation-to-translation weighting and yields an interpretable, scale-covariant RMS displacement in meters.
- **Transferable differentiable supervision for articulated learning**: The swap-invariant $(\bm{s}, D)$ and annealed soft-min surrogates can directly replace multi-head classification, axis cosine, origin $L^2$, and limit $L^1$ losses in end-to-end URDF reconstruction or generation models, avoiding brittle multi-task loss balancing.

## Limitations & Future Work
- **Restricted natively to one-DOF joints and open kinematic trees**: Multi-DOF joints (spherical, universal, planar, cylindrical) must be factored into non-unique chains of one-DOF primitives with massless intermediate links, and closed kinematic loops (e.g., four-bar linkages) are not yet supported.
- **Linearization gap at large swept angles**: $E_B$ equals the exact RMS material displacement of the linearized twist field rather than post-exponential finite $SE(3)$ displacements, so tightening swept-motion bounds under large rotational discrepancies remains open.
- **Edge-dependent kinetic norms under topology edits fall outside the metric proofs**: While $E^{\mathrm{tree}}$ is a proven metric under a fixed global norm (Theorem B.20) and $E_B^{\mathrm{fixed\text{-}tree}}$ is a metric for a fixed skeleton (Theorem B.22), combining topology-editing contractions/expansions with per-edge link-dependent bodies alters which body weights which joint and is currently used only as a score without metric-axiom guarantees.
- **Limited statistical resolution on the 200-object subset**: Bootstrap confidence intervals in Table 6 overlap among the top three methods on $E_\alpha^{\phi,\mathrm{tree}}$ (paired difference between the top two has 95% CI $[-0.091, 0.012]$), and methods are evaluated with their native input modalities rather than a standardized input setting.

## Related Work & Insights
- **vs. Per-component kinematic protocols (Articulate-Anything, Ditto, SPARK, Real2Code)**: Prior protocols evaluate subsets of type, axis, origin, and limits separately and aggregate via thresholds, suffering from self-error under axis reversal, near-parallel origin blow-up, and inability to score continuous joints; ArticulateArena replaces them with a single representation-invariant metric.
- **vs. Rigid-body displacement metrics (Kazerounian & Rastegar 1992; Park 1995)**: Classical mechanism-design object norms measure distances between individual rigid poses using inertia moments, but do not model bounded or unbounded joint motion ranges; this work extends that physical inner product to endpoint-twist pairs, compactification, and tree edit distances.
- **vs. Generic tree edit distance (Zhang & Shasha 1989; Pawlik & Augsten 2016)**: Standard tree edit distances rely on manual insertion/deletion penalties $\lambda$ that cause discontinuities and error capping on kinematic trees; anchoring edit costs to the fixed joint $J_0$ unifies topology and motion errors on one physical scale.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly synthesizes screw theory, $\mathbb{Z}_2$ quotient geometry, kinetic-energy inner products, radial compactification, and motion-aware tree edit distance to solve a foundational evaluation gap.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Rigorous proofs, thorough perturbation and scale calibrations, and a 20K benchmark re-evaluating eight methods, though the empirical comparison covers 200 objects across heterogeneous input modalities with overlapping top-three intervals.
- Writing Quality: ⭐⭐⭐⭐⭐ Sharp motivation, restrained notation, clear proofs in the appendix, and concrete diagnostics that expose every pathology of existing protocols.
- Value: ⭐⭐⭐⭐⭐ Strong candidate to become the standard kinematic counterpart to Chamfer distance for articulated-object reconstruction and generation, reinforced by ArticulateArena-20K and differentiable training surrogates.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] GeoPredict: Leveraging Predictive Kinematics and 3D Gaussian Geometry for Precise VLA Manipulation](../../CVPR2026/robotics/geopredict_leveraging_predictive_kinematics_and_3d_gaussian_geometry_for_precise.md)
- [\[CVPR 2026\] Hoi! - A Multimodal Dataset for Force-Grounded, Cross-View Articulated Manipulation](../../CVPR2026/robotics/hoi_-_a_multimodal_dataset_for_force-grounded_cross-view_articulated_manipulatio.md)
- [\[NeurIPS 2026\] URDF-Anything+: End-to-End Generation for Simulation-Ready Articulated Assets](../../NeurIPS2026/robotics/urdf-anything_end-to-end_generation_for_simulation-ready_articulated_assets.md)
- [\[CVPR 2026\] Physically Ground Commonsense Knowledge for Articulated Object Manipulation with Analytic Concepts](../../CVPR2026/robotics/physically_ground_commonsense_knowledge_for_articulated_object_manipulation_with.md)
- [\[ICCV 2025\] Adaptive Articulated Object Manipulation On The Fly with Foundation Model Reasoning and Part Grounding](../../ICCV2025/robotics/adaptive_articulated_object_manipulation_on_the_fly_with_foundation_model_reason.md)

</div>

<!-- RELATED:END -->

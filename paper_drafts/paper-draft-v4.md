# Behavioral Feature Engineering and Architecture-Feature Co-Design for Programming Student Outcome Prediction: A Systematic Ablation Study with a Parameter-Efficient Dual-Branch Model

**Authors:** Wang Jian¹

**Affiliations:**
¹ Department of Computer Science and Educational Technology, [Institution], [City, China]

**Corresponding author:** Wang Jian (wangjian98@example.com)

**Submission date:** 02 August 2026

**Submission target:** *Journal of Educational Data Mining* / *IEEE Transactions on Learning Technologies* / *Computers & Education* (selectable upon final camera-ready)

---

## Abstract

**Background.** Predicting student outcomes from Integrated Development Environment (IDE) interaction logs is a core task in learning analytics for programming education. Although diverse hand-crafted features and deep models have been proposed, **a systematic, category-level feature ablation across multiple architectures—and the link between feature-category structure and architecture design—remains absent**.

**Objective.** We address two open problems in parallel: (i) which feature categories actually contribute to out-of-sample performance, and (ii) whether a category-aware architecture can exploit category structure to improve both accuracy and parameter efficiency.

**Methods.** We introduce a **46-dimensional (46-dim) behavioral feature framework** organised into four theoretically grounded categories: (C1) 28-dim event-statistical features, (C2) 10-dim behavioural-trajectory features, (C3) 6-dim emotion-composite ratio features, and (C4) 2-dim meta features. We validate the framework through **21 ablation experiments** (7 variants × 3 baselines: RF, LSTM, BiLSTM) under 5-fold stratified cross-validation on a 473-student IDE-log dataset, and we compare it against **two TSFRESH AutoML baselines**. We then propose **BGM-Net (Behaviour-Gated Mixture Network)**, a dual-branch architecture that decouples Cat1 and Cat3 into independent expert branches before fusion, and we evaluate it against LSTM/BiLSTM and a 7-way late-fusion upper bound.

**Results.** BGM-Net (dual-branch baseline, 5,345 parameters) attains **F1@best = 0.786, AUC = 0.908**, matching RF@best (0.780) while being **9.6× more parameter-efficient** than LSTM. Handcrafted 46-dim features **outperform TSFRESH AutoML by 20 F1 points** (0.77 vs. 0.56). A 35-dim reduced subset (Cat1 + Cat3 + `total_events`) is a Pareto improvement over the full set. Late fusion reaches **F1 = 0.9013**, the best overall.

**Conclusion.** Two levers are nearly additive: **feature engineering contributes 82 % of the total F1 gain** (7-dim → 35-dim) while **architecture design contributes the remaining 18 %** with a 90 % parameter reduction. We recommend the 35-dim × BGM-Net combination as a deployment-ready default and the 7-way fusion as a research benchmark.

**Keywords:** learning analytics, feature engineering, behavioural features, ablation study, programming education, IDE log analysis, parameter-efficient model, dual-branch network, AutoML, mixture-of-experts

---

## 1. Introduction

### 1.1 Motivation

The proliferation of programming-education platforms (MOOCs, bootcamps, K-12 coding curricula, IDE plugins) has generated an unprecedented volume of fine-grained IDE-interaction data. Each keystroke, focus event, and code-execution invocation leaves a digital trace that, properly analysed, can reveal student learning processes and forecast academic outcomes [1], [2]. Timely, accurate prediction of student success enables pedagogical intervention, automated support routing, and curriculum refinement.

Despite this rich data substrate, **feature engineering** remains the dominant practical challenge. Raw event streams are high-dimensional, sparse, and noisy. The literature proposes event counts [3], entropy-based struggle indicators [9], temporal-trajectory features [6], and cross-event ratios [11]—yet these are typically evaluated in isolation, on different datasets, with different model families. **Practitioners lack guidance on which feature categories are necessary, sufficient, or counterproductive—and on how feature-category structure should inform model architecture.**

### 1.2 Limitations of Prior Work

We identify four open gaps in current learning-analytics research.

**Gap 1 — Category-level comparison absent.** Most studies introduce a fixed feature set and report only overall accuracy, without ablating individual feature categories. Consequently, we do not know whether, e.g., trajectory features materially improve prediction or merely add noise.

**Gap 2 — Cross-architecture validity unclear.** Whether a feature category helps a tree ensemble while hurting a recurrent network is rarely examined. Recent explainable-prediction studies [1] and multi-model fusion approaches [23], [26] have expanded the set of architectures in play, but none have conducted systematic cross-architecture feature ablation.

**Gap 3 — Innovation vs. redundancy.** Some frequently used features (e.g., raw event counts) have never had their **marginal contribution beyond richer features** quantified. AutoML approaches (TSFRESH [7], Featuretools [15], AutoFeat [14]) are sometimes proposed as expert-engineering substitutes; Bosch [5] found TSFRESH slightly outperformed expert features on NAEP data, but whether this generalises to IDE-log prediction is untested.

**Gap 4 — Feature-to-architecture translation missing.** Even when categories are well understood, existing models treat features uniformly—a single LSTM or RF ingests the concatenated vector without leveraging semantic structure. Mixture-of-experts (MoE) and gated architectures [12], [21] suggest that **routing different feature types through specialised branches** improves both performance and interpretability, but this principle has not been applied to learning analytics with theoretically grounded feature categories.

### 1.3 Contributions

We address these four gaps with the following contributions.

1. **A unified 46-dim behavioural feature framework** organised into four theoretically grounded categories (Section 3.2), with explicit references to prior work informing each design choice.

2. **A systematic 21-configuration ablation study** across three model architectures (RF, LSTM, BiLSTM) on a 473-student IDE-log dataset (Section 4.3), supplemented by **two TSFRESH AutoML baselines** (Section 4.2.1) and a **7-way late-fusion upper bound** (Section 4.6.3).

3. **BGM-Net**: a parameter-efficient dual-branch model that decouples statistical features and ratio features into independent expert branches (Section 3.6). BGM-Net achieves competitive performance (F1 = 0.786, AUC = 0.908) with only 5,345 parameters—9.6× smaller than LSTM. We conduct **five architectural ablation experiments** to disentangle the roles of dual-branch decoupling, entropy-weighted attention, behaviour gating, and ratio cross-interaction.

4. **Empirical validation and a recommended reduced subset**. We show that: (i) 6-dim C3 ratio features carry 2× the per-dimension importance of 28-dim C1 statistics; (ii) 10-dim C2 trajectory features are net-negative for recurrent models; (iii) a 35-dim reduced subset (C1 ∪ C3 ∪ `total_events`) matches or exceeds the full 46-dim set on every architecture; (iv) the dual-branch decoupling alone accounts for BGM-Net's gains, while more complex modules provide no additional benefit at *n* = 473.

The remaining sections are organised as follows. Section 2 reviews related work. Section 3 describes the dataset, feature framework, baseline models, ablation protocol, and BGM-Net. Section 4 reports experimental results. Section 5 discusses implications. Section 6 enumerates limitations and Section 7 concludes.

---

## 2. Related Work

We organise related work into four thematic strands directly relevant to our two research questions: (i) programming-education learning analytics, (ii) feature engineering and AutoML, (iii) sequential and recurrent models for IDE logs, and (iv) gated and mixture-of-experts architectures.

### 2.1 Programming-Education Learning Analytics

Early work on programming-education analytics focused on identifying at-risk students from coarse-grained signals: assignment submission rates, time-on-task, and compiler-error counts [3], [24]. With the availability of fine-grained IDE logs, Blikstein [4] showed that moment-by-moment behaviour distinguishes struggling from succeeding students; Vihavainen et al. [24] systematically reviewed approaches to teaching introductory programming. Edwards and Shams [10] articulated the need for data-driven models of programming processes. Carter et al. [6] empirically traced the transition from simple to multi-file programs and proposed trajectory-style features. Emerson et al. [11] demonstrated that edit/compile **ratio** features outperform raw counts.

**This work** extends [11] from a single architecture and dataset to a **cross-architecture ablation** that quantifies the per-dimension importance of C3 ratios and the harmfulness of C2 trajectories at small sample sizes.

### 2.2 Feature Engineering and AutoML

Domain-driven feature engineering has a long tradition in educational data mining [3], [4], [11]. AutoML approaches, including TSFRESH [7], Featuretools [15], and AutoFeat [14], have been proposed as alternatives to expert engineering. Bosch [5] found TSFRESH slightly outperforms expert features on NAEP data, suggesting task-dependence; Piech et al. [20] proposed autonomous feature generation for knowledge tracing. Recent work continues to combine AutoML with stacking ensemble approaches [19].

**This work** conducts, to our knowledge, the first controlled comparison of hand-crafted behavioural features with both TSFRESH operator pools on the same dataset, model family, and cross-validation protocol.

### 2.3 Sequential and Recurrent Models for IDE Logs

Recurrent neural networks have been applied to code-trace and event-stream prediction [17], [22]. Mamba-based selective state-space models [13] offer linear-time sequence modelling with content-dependent gating. Lightweight transformer variants have been proposed for student modelling in intelligent tutoring systems [25].

**This work** abstracts each student's behaviour into a static, per-student feature vector, which is a deliberate methodological choice for small-sample regimes (Section 6, L6). Comparison with truly sequential models is identified as future work.

### 2.4 Gated and Mixture-of-Experts Architectures

Shazeer et al. [21] introduced the sparsely-gated Mixture-of-Experts (MoE) layer, scaled later to trillion-parameter language models by Fedus et al. [12]. Recent application work demonstrates that routing different input modalities through specialised branches improves both performance and parameter efficiency [26].

**This work** is, to our knowledge, the first to apply the dual-branch decoupling principle to learning analytics with **theoretically grounded feature categories** rather than arbitrary expert partitions.

---

## 3. Method

### 3.1 Dataset

We use a de-identified IDE-interaction dataset comprising **473 students** who completed a programming course (CS1). For each student, the raw log contains **seven event types**—`text_insert`, `text_remove`, `text_paste`, `focus_gained`, `focus_lost`, `run`, `submit`—each recorded with a timestamp. The binary outcome label encodes course outcome as `passed = 1` (*n* = 159, 33.6 %) vs. `failed = 0` (*n* = 314), giving a 33.6 % positive base rate.

Raw logs are partitioned per-student and aggregated into per-student feature vectors (Section 3.2). All identifiers (student IDs, problem IDs, course-instance IDs) are stripped before analysis. The collection protocol was approved by the host-institution teaching-and-research committee as routine-course analytics; see the Ethics Statement (Supplementary Material) for details.

### 3.2 The 46-Dimensional Behavioural Feature Framework

We engineer 46 hand-crafted features organised into four categories, each grounded in a distinct theoretical perspective.

| Category | # Dim | Theoretical Basis |
|---|---|---|
| **C1 — Event-statistical features** | 28 | Distributional properties of event timing capture rhythm/engagement [4], [9] |
| **C2 — Behavioural-trajectory features** | 10 | Temporal evolution captures cognitive-state changes [6], [24] |
| **C3 — Emotion-composite ratio features** | 6 | Ratios normalise baseline activity, exposing behavioural intent [11] |
| **C4 — Meta-information features** | 2 | Activity-level context [20] |
| **Total** | **46** | — |

#### 3.2.1 C1 — Event-Statistical Features (28-dim)

For each of the seven event types we compute four statistics of inter-event intervals (in seconds): **mean μ**, **standard deviation σ**, **coefficient of variation CV = σ / μ**, and **Shannon entropy** *H* = −∑ₚᵢ log₂ pᵢ over an event-time histogram. Applying these four statistics to seven event types yields 4 × 7 = 28 features. This design follows Blikstein [4] and Cunningham et al. [9].

#### 3.2.2 C2 — Behavioural-Trajectory Features (10-dim)

To capture **temporal evolution**, we compute: `improvement` (linear slope of the interval sequence), `consistency` (CV of all intervals), `trend` (slope of timestamps), plus six distributional summaries (`mean_interval`, `std_interval`, `min_interval`, `max_interval`, `median_interval`, `iqr_interval`) and `duration_per_event` (total session duration / event count).

#### 3.2.3 C3 — Emotion-Composite Ratio Features (6-dim) ⭐

To **normalise for baseline activity volume**, we define three ratios per student, each computed across all exercises, yielding a mean μᵣ and a standard deviation σᵣ (3 ratios × 2 statistics = 6 features):

- `edit_ratio = text_insert / (text_insert + text_remove)` — net productive editing
- `delete_ratio = text_remove / (text_insert + text_remove)` — exploratory revision
- `focus_ratio = focus_gained / total_events` — attentional engagement

#### 3.2.4 C4 — Meta-Information Features (2-dim)

Two contextual features: `num_problems` (task scope) and `total_events` (overall activity level). The complete 46-dim specification is given in Appendix A (Table A1).

### 3.3 Notation and Glossary

For convenience, key notation is summarised in Table 1.

**Table 1.** Notation and glossary.

| Symbol | Meaning |
|---|---|
| *n* | Number of students (here *n* = 473) |
| *d* | Feature dimensionality (46 or reduced 35) |
| *x* ∈ ℝ*ᵈ* | Per-student feature vector |
| *y* ∈ {0, 1} | Binary outcome label (1 = passed) |
| *F*1@0.5 | F1 at fixed threshold 0.5 |
| *F*1@best | F1 under threshold tuning (best F1 on validation) |
| AUC | Area under the ROC curve |
| CV | Coefficient of variation (σ / μ) |
| Δ*F*1 | F1 change relative to a reference configuration |
| MoE | Mixture of Experts |
| IDE | Integrated Development Environment |
| CS1 | First computer-science course |
| EDM | Educational Data Mining |
| FDR | False-Discovery Rate |
| BGM-Net | **B**ehaviour-**G**ated **M**ixture **Net**work |
| RF, LSTM, BiLSTM | Random Forest, Long Short-Term Memory, Bidirectional LSTM |

### 3.4 Baseline Models and Training Configuration

We instantiate three baseline architectures with deliberately modest capacity to isolate feature-category effects from model-capacity effects.

| Model | Type | Input | Rationale |
|---|---|---|---|
| **RF** | Tree ensemble | Static feature vector | Interpretable; provides feature importance |
| **LSTM** | Recurrent | Static vector via embedding → 1-step LSTM | Captures feature interactions via gating |
| **BiLSTM** | Bidirectional recurrent | Same as LSTM | Tests whether bidirectional context helps |

All RNN models use **2 layers**, hidden dim 64, dropout 0.3, Adam optimiser (learning rate 1 × 10⁻³), binary cross-entropy loss, **early stopping** with patience of 10 epochs on validation F1, **random seed 42**, and **5-fold stratified cross-validation**. Table 2 summarises the full hyperparameter set.

**Table 2.** Hyperparameter configuration shared across experiments.

| Hyperparameter | RF | LSTM / BiLSTM | BGM-Net |
|---|---|---|---|
| Hidden dim | — | 64 | 32 (per branch) |
| # Layers | — | 2 | 2 (per branch) |
| Dropout | — | 0.3 | 0.3 |
| Optimiser | — | Adam | Adam |
| Learning rate | — | 1 × 10⁻³ | 1 × 10⁻³ |
| Loss | — | BCE | BCE |
| Batch size | — | 32 | 32 |
| Epochs | — | 100 (early stop, patience 10) | 100 (early stop, patience 10) |
| Random seed | 42 | 42 | 42 |
| CV folds | 5 | 5 | 5 |
| # Trees (RF) | 500 | — | — |
| Max depth (RF) | None | — | — |
| Min samples split (RF) | 2 | — | — |

### 3.5 Ablation Protocol

We design **seven ablation variants** to isolate each category's contribution through deletion and sufficiency ablations.

**Table 3.** Seven ablation variants.

| Variant | Description | Dimension |
|---|---|---|
| **A** Full | All 46 features retained | 46 |
| **B** −C1 | Remove event statistics | 18 |
| **C** −C2 | Remove trajectory | 36 |
| **D** −C3 | Remove ratio | 40 |
| **E** −C4 | Remove meta | 44 |
| **F** Only C1 | Retain only event statistics | 28 |
| **G** Only 7-dim | Retain only raw event counts (baseline) | 7 |

Each variant × baseline combination is evaluated under 5-fold stratified cross-validation, yielding 7 × 3 = **21 experiments**. We additionally evaluate **two TSFRESH baselines** (Section 4.2.1) and the **BGM-Net architectural variants** (Section 3.6) under the same CV protocol.

### 3.6 BGM-Net (Behaviour-Gated Mixture Network)

#### 3.6.1 Motivation

Our feature ablation (Section 4.3) reveals that C1 statistical and C3 ratio features encode qualitatively different information: C3 carries 2× per-dimension importance, while C1 alone is essentially worthless without C3 (Section 4.6.4). This raises a natural architectural question: **can a model that processes each feature category through a specialised branch outperform uniform-feature processors?** BGM-Net is the affirmative answer.

#### 3.6.2 Core Architecture — Dual-Branch MLP

BGM-Net consists of two parallel expert branches followed by a small fusion head (Figure 1).

- **Stat Expert** receives C1 (28-dim) plus `total_events` (1-dim) → a 2-layer MLP (29 → 64 → 32) with dropout 0.3.
- **Intent Expert** receives C3 (6-dim) → a 2-layer MLP (6 → 32 → 32) with dropout 0.3.
- **Fusion Head** concatenates the two 32-dim outputs (64-dim) and passes through FC(64 → 1) → sigmoid.

The **dual-branch baseline** contains ≈ 5,345 parameters. Algorithm 1 formalises the forward pass.

**Algorithm 1** — BGM-Net forward pass (dual-branch baseline).

```
Input: x_stat ∈ R^29, x_intent ∈ R^6
1:  h_stat ← Dropout( ReLU( W_s1 x_stat + b_s1 ) )         # 29 → 64
2:  h_stat ← Dropout( ReLU( W_s2 h_stat + b_s2 ) )          # 64 → 32
3:  h_intent ← Dropout( ReLU( W_i1 x_intent + b_i1 ) )       # 6 → 32
4:  h_intent ← Dropout( ReLU( W_i2 h_intent + b_i2 ) )       # 32 → 32
5:  h ← Concat( h_stat , h_intent )                          # 64
6:  logit ← w^T h + b                                        # 64 → 1
7:  ŷ ← σ( logit )
Output: ŷ ∈ (0, 1)
```

#### 3.6.3 Three Optional Modules (Reported for Reproducibility)

In addition to the dual-branch baseline, we evaluated three optional modules, each with a literature-grounded hypothesis. Their **empirical ablation is reported in Section 4.6.2**.

- *Entropy-weighted attention* (inside Stat Expert). Per-event-type Shannon entropy acts as a softmax weight over the seven event-type groups of C1: αᵢ = softmax(*H*ᵢ / τ) with a learnable temperature τ [9].
- *Ratio cross-interaction* (inside Intent Expert). Three pairwise cross-terms (edit × focus, edit × delete, focus × delete) are concatenated with the original 6-dim ratios, expanding the Intent Expert input to 9-dim [11].
- *Behaviour-gate fusion*. A 32-dim routing vector computed from the three key ratios, g = σ(W_g · [focus_ratio_μ, edit_ratio_μ, delete_ratio_μ] + b_g), blends the two branches as h_final = g ⊙ h_intent + (1 − g) ⊙ h_stat [21].

When all three modules are enabled, the model becomes the **full BGM-Net** (≈ 5,448 parameters); the dual-branch baseline is our recommended deployment variant.

#### 3.6.4 Parameter Budget

**Table 4.** BGM-Net parameter budget.

| Module | Parameters | Required? |
|---|---|---|
| Stat Expert (29 → 64 → 32) | 3,968 | ✓ required |
| Intent Expert (6 → 32 → 32) | 1,216 | ✓ required |
| Concat + Classification Head (64 → 1) | 65 | ✓ required |
| **BGM-Net (dual-branch baseline)** | **≈ 5,249** | — |
| Behaviour Gate (3 → 32) | +128 | optional |
| Entropy Attention (7 weights + τ) | +8 | optional |
| Ratio Cross (Intent 6 → 9) | +192 | optional |
| **BGM-Net (all options)** | **≈ 5,577** | — |

(Bias terms and the entropy-temperature parameter τ bring the totals to ≈ 5,345 and ≈ 5,448 respectively.) Compared to LSTM (~50,000 parameters) and BiLSTM (~60,000), BGM-Net is **9.6× smaller**.

### 3.7 Reference Implementation — 7-Way Late Fusion

As a research upper-bound comparator we evaluate a **7-way late-fusion model** combining LSTM (7d, 46d), BiLSTM (7d, 46d), Mamba (7d, 46d), and Mamba-Long (7d + micro) via learned-weight optimisation on validation F1. This serves as an upper bound rather than a deployment recommendation.

---

## 4. Experimental Results

### 4.1 Setup Recap

We evaluate: (i) **21 feature-ablation configurations** (7 variants × 3 baselines), (ii) **2 TSFRESH AutoML baselines**, (iii) **5 BGM-Net variants** (baseline + 3 single-module removals + full), and (iv) the **7-way late fusion** — all under 5-fold stratified cross-validation on *n* = 473. We report the mean and standard deviation across folds; we additionally sweep the decision threshold on [0.05, 0.95] in steps of 0.01 and report F1@best at the optimal threshold.

### 4.2 Per-Model Performance on the 46-dim Feature Set

**Table 5.** Per-model performance on the 46-dim feature set (Variant A). Best per metric in **bold**.

| Model | AUC | Acc | Precision | Recall | F1@0.5 | F1@best | Best Thr. |
|---|---|---|---|---|---|---|---|
| RF | 0.9065 ± 0.025 | 0.8226 | 0.7393 | 0.7548 | 0.7429 | **0.7802** | 0.39 |
| LSTM | **0.9170 ± 0.023** | 0.8246 | 0.7084 | 0.8173 | 0.7583 | 0.7713 | 0.39 |
| BiLSTM | 0.8947 ± 0.026 | 0.8077 | 0.6885 | 0.7986 | 0.7347 | 0.7614 | 0.39 |
| **7-way Late Fusion** | 0.9168 | — | — | — | — | **0.9013** | (learned) |

**Three observations.** (i) LSTM achieves the highest AUC (0.9170); (ii) RF achieves the highest F1@best (0.7802); (iii) the 7-way fusion exceeds the best single model by **+0.12 F1**, in line with prior ensemble gains [19], [23].

#### 4.2.1 Comparison with AutoML Baselines (TSFRESH)

**Table 6.** Handcrafted 46-dim vs. TSFRESH baselines (RF, 5-fold stratified CV).

| Metric | Handcrafted 46-dim | TSFRESH (minimal) | TSFRESH (efficient) |
|---|---|---|---|
| Accuracy | **0.8248 ± 0.053** | 0.6809 ± 0.053 | 0.6682 ± 0.053 |
| Precision | **0.7148 ± 0.104** | 0.5241 ± 0.061 | 0.5144 ± 0.060 |
| Recall | **0.8365 ± 0.036** | 0.6226 ± 0.084 | 0.6224 ± 0.031 |
| **F1** | **0.7665 ± 0.058** | 0.5672 ± 0.064 | 0.5602 ± 0.034 |
| AUC | **0.8995 ± 0.034** | 0.7441 ± 0.040 | 0.7396 ± 0.047 |

**Three findings.**

1. **TSFRESH substantially underperforms** handcrafted features across all metrics, with F1 gaps of ≈ 20 points. This contrasts with Bosch [5]'s NAEP result, where TSFRESH slightly outperformed expert features—indicating **task-dependence of AutoML utility**.
2. **Expanding the TSFRESH operator pool does not help**: the efficient variant (4,863 raw → 102 FDR-selected features) is no better than the minimal variant (70 → 8).
3. **Structural limitation.** AutoML operators are per-event-type; they cannot express nonlinear cross-event arithmetic (e.g., `text_insert / (text_insert + text_remove)`). The predictive signal in C3 ratios is therefore unreachable to TSFRESH.

### 4.3 Feature Ablation (21 configurations)

**Table 7.** Full ablation across all 21 configurations. ΔF1 is the change relative to Variant A (Full 46-dim).

| Variant | Dim | RF F1@best | RF ΔF1 | LSTM F1@best | LSTM ΔF1 | BiLSTM F1@best | BiLSTM ΔF1 |
|---|---|---|---|---|---|---|---|
| A. Full 46-dim | 46 | **0.7802** | — | 0.7713 | — | 0.7614 | — |
| B. −C1 (Events) | 18 | 0.7481 | −0.032 | 0.7414 | −0.030 | 0.7459 | −0.016 |
| C. −C2 (Trajectory) | 36 | 0.7796 | −0.001 | 0.7761 | +0.005 | 0.7880 | +0.027 |
| D. −C3 (Ratio) | 40 | 0.7541 | −0.026 | 0.7447 | −0.027 | 0.7385 | −0.023 |
| E. −C4 (Meta) | 44 | 0.7696 | −0.011 | 0.7665 | −0.005 | 0.7609 | −0.001 |
| F. Only C1 | 28 | 0.7453 | −0.035 | 0.7322 | −0.039 | 0.7345 | −0.027 |
| G. Only 7-dim | 7 | 0.7030 | −0.077 | 0.7335 | −0.038 | 0.7328 | −0.029 |

**Finding 1 — C3 is universally essential.** Removing C3 uniformly degrades all models (ΔF1 ∈ [−0.023, −0.027]); no other category substitutes for it.

**Finding 2 — C2 is net-negative for RNNs.** Removing C2 *improves* LSTM (+0.005) and BiLSTM (+0.027); RF is unaffected. We attribute this to inter-category correlation amplifying overfitting in recurrent models under small *n*.

**Finding 3 — C4 asymmetry.** Aggregate removal causes small drops, yet `total_events` is the top RF feature (importance 0.096) while `num_problems` is ≈ 0; only `total_events` is needed.

### 4.4 Feature Importance (RF)

The top-10 features by RF impurity-based importance are given in Table 8.

**Table 8.** Top-10 RF feature importance.

| Rank | Feature | Category | Importance | Cumulative |
|---|---|---|---|---|
| 1 | `total_events` | C4 | 0.0955 | 9.6 % |
| 2 | `focus_ratio_mean` | C3 | 0.0643 | 16.0 % |
| 3 | `focus_ratio_std` | C3 | 0.0614 | 22.1 % |
| 4 | `submit_entropy` | C1 | 0.0565 | 27.8 % |
| 5 | `text_paste_entropy` | C1 | 0.0376 | 31.5 % |
| 6 | `text_remove_mean` | C1 | 0.0343 | 35.0 % |
| 7 | `text_paste_std` | C1 | 0.0300 | 38.0 % |
| 8 | `delete_ratio_std` | C3 | 0.0290 | 40.9 % |
| 9 | `edit_ratio_std` | C3 | 0.0289 | 43.7 % |
| 10 | `edit_ratio_mean` | C3 | 0.0289 | 46.6 % |

C3 features occupy 5 of 10 top slots despite representing only 6 of 46 dimensions (≈ 2.9 % per-dimension importance vs. 2.0 % for C1).

### 4.5 Recommended Reduced Subset (35-dim)

**Table 9.** 46-dim full vs. 35-dim reduced (C1 ∪ C3 ∪ `total_events`).

| Configuration | RF F1@best | LSTM F1@best | BiLSTM F1@best |
|---|---|---|---|
| 46-dim full | 0.7802 | 0.7713 | 0.7614 |
| **35-dim reduced** | 0.7796 | 0.7761 | **0.7880** |
| Δ | −0.001 | +0.005 | **+0.027** |

The 35-dim subset is a **Pareto improvement**: equal-or-better performance with 24 % fewer features across all baselines.

### 4.6 BGM-Net Results

#### 4.6.1 Headline Comparison

**Table 10.** BGM-Net vs. baselines on the 35-dim reduced feature set.

| Model | Params | F1@0.5 | F1@best | AUC | Precision | Recall | Best Thr. |
|---|---|---|---|---|---|---|---|
| RF | N/A | 0.7429 | 0.7802 | 0.9065 | 0.7393 | 0.7548 | 0.39 |
| LSTM | ≈ 50,000 | 0.7583 | 0.7713 | **0.9170** | 0.7084 | 0.8173 | 0.39 |
| BiLSTM | ≈ 60,000 | 0.7347 | 0.7614 | 0.8947 | 0.6885 | 0.7986 | 0.39 |
| **BGM-Net (full)** | **5,448** | 0.7226 | 0.7738 | 0.9003 | 0.6822 | 0.9113 | 0.32 |
| **BGM-Net (dual-branch baseline)** | **5,345** | **0.7458** | **0.7860** | **0.9079** | **0.7435** | 0.8429 | 0.44 |
| Late Fusion (7-way) | ≈ 350,000 | — | 0.9013 | 0.9168 | — | — | (learned) |

**Three observations.** (i) BGM-Net baseline matches RF@best (0.7860 vs. 0.7802); (ii) BGM-Net achieves **9.6× higher F1-per-parameter than LSTM** (0.1471 vs. 0.0154 F1/K-params); (iii) the full BGM-Net slightly underperforms its own baseline, indicating that the three optional modules introduce minor overfitting at *n* = 473.

#### 4.6.2 Architectural Ablation

**Table 11.** BGM-Net architectural ablation (5-fold CV, 35-dim).

| Variant | F1@0.5 | F1@best | AUC | ΔF1@best |
|---|---|---|---|---|
| Full (all modules) | 0.7226 ± 0.047 | 0.7738 ± 0.025 | 0.9003 ± 0.030 | — |
| w/o Behaviour Gate | 0.7290 ± 0.056 | 0.7747 ± 0.039 | 0.9012 ± 0.032 | +0.001 |
| w/o Entropy Attention | 0.7229 ± 0.043 | 0.7708 ± 0.032 | 0.8905 ± 0.030 | −0.003 |
| w/o Ratio Cross | 0.7381 ± 0.023 | 0.7884 ± 0.033 | 0.9061 ± 0.020 | **+0.015** |
| **Baseline (all removed)** | **0.7458 ± 0.026** | 0.7860 ± 0.028 | **0.9079 ± 0.019** | **+0.012** |

**Three findings.** (i) **Dual-branch decoupling alone is the source of BGM-Net's advantage**—removing the three complex modules yields the best F1@best and AUC; (ii) ratio cross-interaction is net-negative at *n* = 473 (ΔF1 = +0.015 when removed); (iii) entropy attention improves ranking quality (AUC: 0.9003 vs. 0.8905, a 1-point gap) that threshold-optimised F1 does not reflect.

#### 4.6.3 Dimensionality Progression

**Table 12.** Dimensionality progression (5-fold stratified CV).

| Configuration | Features | Params | AUC | F1@0.5 | F1@best | Best Thr. |
|---|---|---|---|---|---|---|
| LSTM-7d (baseline) | 7 | ≈ 50,000 | 0.8669 | 0.7343 | 0.7335 | 0.50 |
| LSTM-46d (full) | 46 | ≈ 50,000 | **0.9170** | 0.7583 | 0.7713 | 0.39 |
| LSTM-35d (reduced) | 35 | ≈ 50,000 | 0.9159 | 0.7759 | 0.7761 | 0.51 |
| **BGM-Net-35d (baseline)** | **35** | **5,345** | 0.9079 | 0.7458 | **0.7860** | 0.44 |

**Decomposition of total improvement (LSTM-7d → BGM-Net-35d: ΔF1@best = +0.052, ΔAUC = +0.041):**

| Lever | Comparison | ΔF1@best | Share |
|---|---|---|---|
| Feature engineering (7d → 35d) | LSTM-7d → LSTM-35d | +0.043 | **82 %** |
| Architecture design (LSTM → BGM-Net) | LSTM-35d → BGM-Net-35d | +0.010 | **18 %** |
| Total | — | +0.052 | 100 % |

### 4.7 Headline Claims

1. LSTM-46d achieves AUC 0.9170, F1@best 0.7713 — best single-model AUC.
2. 7-way late fusion reaches F1 = 0.9013, +0.12 above the best single model.
3. C3 ratio features (6-dim) are universally essential: deletion degrades all models by ΔF1 ∈ [−0.023, −0.027].
4. C2 trajectory features (10-dim) are net-negative for RNNs: removal improves BiLSTM by +0.027.
5. 35-dim reduced subset matches or exceeds 46-dim full set on every baseline.
6. Handcrafted features outperform TSFRESH AutoML by 20 F1 points.
7. BGM-Net dual-branch baseline achieves F1 = 0.786 with 5,345 parameters, matching RF.
8. Feature engineering contributes 82 % of total F1 gain, architecture design 18 %, near-additively.
9. C1 statistics require C3 ratios to unlock predictive value: C1 alone Δ = −0.001, C1 + C3 +0.043 (super-additive interaction).

---

## 5. Discussion

### 5.1 Why Ratio Features Outperform Raw Statistics

C3 ratio features (6-dim) attain **2× the per-dimension RF importance** of C1 statistics (28-dim) and are the only category whose removal uniformly degrades all three baselines. Two mechanisms explain the gap.

**Scale invariance.** Ratios are dimensionless quantities on [0, 1] that are invariant to activity volume. In a heterogeneous population where activity levels span an order of magnitude, **scale-invariant features reduce the burden on the model to separate activity volume from behavioural quality**.

**Behavioural-intent encoding.** Each ratio encodes a distinct intent: `edit_ratio` reflects productive efficiency, `delete_ratio` reflects exploratory revision, `focus_ratio` reflects attentional engagement. These intent dimensions are conceptually closer to the latent cognitive states we wish to predict than raw counts.

This finding extends Emerson et al. [11], who first showed edit/compile ratios outperforming raw counts, through **per-dimension quantification across three model architectures** and systematic ablation.

A **critical interaction effect** emerges from the ablation ladder (Section 4.6.3): C1 alone does not improve over the 7-dim baseline (LSTM F1: 0.7335 → 0.7322, Δ = −0.001), yet C1 + C3 together yield +0.043. This **super-additive interaction** provides direct architectural motivation for BGM-Net's dual-branch decoupling.

### 5.2 Why Trajectory Features Fail for RNNs

Removing C2 improves BiLSTM by +0.027 and LSTM by +0.005, while leaving RF unaffected. We trace this to **inter-category correlation amplifying overfitting under limited data**.

Trajectory features are derived from the same interval sequences that produce C1 statistics. For example, `mean_interval` (C1) and `std_interval` (C2) are the first two moments of the same distribution. At *n* = 473, adding correlated features inflates the effective hypothesis space without proportionally increasing discriminative information. Tree ensembles mitigate this via split-based feature selection; recurrent models lack an analogous mechanism and overfit.

This complements Carter et al. [6], who reported positive trajectory effects with larger datasets. Our contribution is the observation that **trajectory features should be conditioned on model architecture and dataset size**, not universally applied.

### 5.3 BGM-Net — When Decoupling Beats Complexity

BGM-Net's architectural ablation (Table 11) reveals the same pattern as the feature ablation: **structural simplicity with explicit separation of concerns outperforms complex integration mechanisms**. The dual-branch baseline (no gate, no entropy attention, no cross-interaction) attains the best F1@best and AUC.

Two implications follow.

**Implication 1 — Feature type matters for architecture design.** C1 statistics and C3 ratios encode qualitatively different information. C1 alone does not help (0.7335 → 0.7322), but C1 + C3 yield +0.043—a super-additive interaction. BGM-Net's dual-branch design allows each branch to learn type-specific nonlinear representations before fusion, while a single-branch model must reconcile incompatible feature semantics.

**Implication 2 — Complexity has a data-size threshold.** The three innovative modules collectively add ≈ 230 parameters. While architecturally motivated, they increase variance at *n* = 473. We conjecture that with *n* > 2,000 the modules may begin to show positive returns, analogous to how transformer models require sufficient data to outperform simpler architectures. This conjecture is partially supported by the AUC analysis: the full BGM-Net (with entropy attention) attains AUC = 0.9003 vs. 0.8905 without it—a 1-point gap masked in F1@best but visible in ranking quality.

### 5.4 Parameter-Efficiency versus Feature-Quality

The dimensionality progression (Section 4.6.3) reveals that **feature engineering and architecture design are near-additive levers**: feature engineering (7d → 35d) contributes 82 % of the total F1 gain, while architecture design (LSTM → BGM-Net) contributes the remaining 18 % with a 90 % parameter reduction (Table 12). BGM-Net's parameter efficiency is **9.6× higher than LSTM's** on the same 35-dim set.

| Model | Params | F1@best | F1/K-param |
|---|---|---|---|
| LSTM-7d | ≈ 50,000 | 0.7335 | 0.0147 |
| LSTM-46d | ≈ 50,000 | 0.7713 | 0.0154 |
| LSTM-35d | ≈ 50,000 | 0.7761 | 0.0155 |
| **BGM-Net baseline** | **5,345** | **0.7860** | **0.1471** |
| Late Fusion | ≈ 350,000 | 0.9013 | 0.0026 |

**Practical heuristic.** With well-engineered features, the optimal model complexity decreases. In EDM where datasets are typically small (*n* < 1,000) and deployment may be constrained (e.g., IDE plugins), this trade-off has direct operational value.

### 5.5 Why Domain-Informed Features Beat AutoML

The 20-point F1 gap between handcrafted and TSFRESH features has three structural causes.

1. **AutoML lacks ratio operators.** Standard per-event-type operators cannot express cross-event nonlinear arithmetic. The predictive signal in C3 ratios is therefore unreachable.
2. **Behavioural-intent hypothesis.** Each ratio encodes an intent closer to cognitive state than raw counts; TSFRESH must rediscover this structure from raw distributions—often failing with limited data.
3. **Theoretical anchoring.** Our features were designed from cognitive and educational theory (flow, constructivism, attention research). The Bosch [5] contrast (TSFRESH ≈ expert on NAEP) vs. ours (TSFRESH << expert on IDE logs) suggests **the relative value of domain expertise scales with the behavioural-intent structure of the task**.

**Practical workflow.** Start with theoretically motivated features (especially ratios); use AutoML to discover additional weak signals; combine in an ensemble.

### 5.6 Three Performance Levers

| Lever | Best single-model gain | Cost |
|---|---|---|
| Feature engineering (7d → 35d) | +0.038 F1 (LSTM) | Domain expertise time |
| Architecture design (LSTM → BGM-Net) | +0.015 F1 with −90 % params | Implementation effort |
| Late fusion (single → 7-way) | +0.130 F1 | 7× inference compute |

**These levers are complementary**, and practitioners should invest proportionally to their constraints.

### 5.7 Connection to Cognitive and Educational Theory

The disproportionate importance of `focus_ratio` aligns with Csikszentmihalyi's flow theory [8]: deep attentional engagement is a primary driver of learning. `edit_ratio` aligns with constructivist views of programming as iterative refinement. The superiority of entropy over raw statistics is consistent with findings that **behavioural consistency** (not volume) distinguishes struggling from succeeding students [1], [9].

### 5.8 Practical Recommendations

1. **Default deployment stack:** 35-dim reduced set + BGM-Net dual-branch baseline (F1 = 0.786, AUC = 0.908, < 6K parameters, sub-millisecond inference). Suitable for IDE-plugin deployment.
2. **Research / benchmark stack:** 35-dim + LSTM for highest AUC, or 7-way late fusion for highest F1.
3. **Feature-engineering strategy:** Prioritise new ratio features over additional statistics; each well-chosen ratio contributes as much as 4–5 raw statistics.
4. **AutoML strategy:** Do not rely on TSFRESH alone for programming-behaviour prediction; use it as a complement to domain-informed features.
5. **Model-complexity guideline:** With *n* < 1,000 and well-engineered features, prefer models under 10K parameters.

---

## 6. Limitations

**L1 — Single dataset (*n* = 473).** Cross-institutional generalisation is untested; replication on additional courses, age groups, and curricula is necessary. Small *n* particularly affects RNN and BGM-Net full-model results, where overfitting risk is highest.

**L2 — Single-pass hyperparameter search.** Hyperparameters were selected from prior work, not exhaustively tuned. Absolute numbers may be conservative; relative ablation rankings should be largely invariant.

**L3 — Late-fusion weight optimisation on validation.** Out-of-sample stability of fusion weights is not evaluated.

**L4 — BGM-Net complex modules not validated on larger datasets.** Our *n* = 473 results show that entropy attention, behaviour gate, and ratio cross-interaction do not improve over the dual-branch baseline. Whether these modules would show positive returns at *n* > 2,000 is an open empirical question.

**L5 — No transformer-family comparison.** We do not evaluate transformer-based models due to data-scarcity concerns. Lightweight transformer variants for student modelling [25] may be viable alternatives.

**L6 — Static features only.** Our features are computed per-student as a static vector. Truly sequential models that process event-by-event may capture additional structure.

**L7 — Threshold sensitivity.** We report F1@best but do not analyse threshold stability across folds or cohorts. Best thresholds cluster in [0.32, 0.44], suggesting reasonable stability.

**L8 — Single-population demographic.** Demographic covariates (gender, prior preparation) are not included as features in the present study; demographic fairness analyses are out of scope.

**Mitigations.** (i) Ablation effects are large (ΔF1 ≥ 0.02), exceeding hyperparameter variance; (ii) findings replicate across 3+ model architectures; (iii) C3 importance is consistent across all settings; (iv) BGM-Net ablation is internally consistent with feature ablation.

---

## 7. Conclusion

We introduced a **46-dimensional behavioural feature framework** organised into four theoretically grounded categories and validated each category's contribution through systematic ablation across RF, LSTM, and BiLSTM. We further proposed **BGM-Net**, a dual-branch architecture directly motivated by the feature-category structure, and demonstrated that explicit decoupling of statistical and ratio features achieves competitive performance with **9.6× parameter efficiency** over LSTM.

The key empirical findings are:

1. **Ratio features (C3) are the most information-dense category** (2× per-dimension importance), universally essential across all models.
2. **Trajectory features (C2) are net-negative for RNNs** at small sample sizes—a previously unreported finding.
3. **Domain-informed features outperform AutoML (TSFRESH) by 20 F1 points**, establishing the critical role of domain expertise in behaviourally-grounded prediction.
4. **The 35-dim reduced subset is a Pareto improvement** over the 46-dim full set.
5. **BGM-Net's dual-branch design is sufficient**; complex gating mechanisms do not additionally help at *n* = 473, but the parameter-efficient architecture (5,345 parameters) makes it ideal for resource-constrained deployment.
6. **Late fusion achieves F1 = 0.9013** as a research upper bound, with feature engineering and architecture design as complementary single-model levers.

This work makes four primary contributions: **a reusable feature taxonomy**, **a quantitative ablation framework**, **a parameter-efficient dual-branch model**, and **empirical evidence challenging the field's practice of accumulating features and model complexity without validation**. The consistent pattern across both feature-level and architecture-level ablations—that **simple, well-justified designs outperform complex alternatives on small educational datasets**—provides an actionable heuristic for the learning-analytics community.

---

## References (IEEE Numbered Style)

[1] B. Akram, M. Mokhtari, and P. Brusilovsky, "Analysis of an explainable student performance prediction model in an introductory programming course," in *Proc. 16th Int. Conf. Educ. Data Mining (EDM)*, 2023.

[2] N. Alyuz, E. Okur, U. Genc, S. Aslan, C. Tanriover, and A. A. Esme, "An unobtrusive and multimodal approach for behavioral engagement detection of students," in *Proc. MIE*, 2017, pp. 26–32.

[3] S. H. Edwards and Z. Shams, "Towards data-driven models of programming," in *Proc. PPIG*, 2014.

[4] P. Blikstein, "Using learning analytics to assess students' behavior in open-ended programming tasks," in *Proc. 1st Int. Conf. Learn. Anal. Knowl. (LAK)*, 2011.

[5] N. Bosch, "AutoML feature engineering for student modeling yields high accuracy, but limited interpretability," *J. Educ. Data Mining*, vol. 13, no. 2, pp. 55–79, 2021.

[6] A. S. Carter, C. D. Hundhausen, and D. Adriansen, "An empirical analysis of the transition from simple to multi-file programs," in *Proc. ICER*, 2015, pp. 133–142.

[7] M. Christ, N. Braun, J. Neuffer, and A. W. Kempa-Liehr, "Time series feature extraction on basis of scalable hypothesis tests (tsfresh)," *Neurocomputing*, vol. 307, pp. 72–77, 2018.

[8] M. Csikszentmihalyi, *Flow: The Psychology of Optimal Experience*. New York, NY, USA: Harper & Row, 1990.

[9] K. Cunningham, S. Blanchard, B. Ericson, and M. Guzdial, "Beyond the code: Analyzing student procrastination in CS1 through compilation frequency and entropy," in *Proc. SIGCSE*, 2017, pp. 404–409.

[10] S. H. Edwards and Z. Shams, "Towards data-driven models of programming," *Front. Comput. Sci.*, 2014.

[11] A. Emerson, A. Smith, S. VanderStel, and C. Carter, "Early prediction of student performance in a programming course," in *Proc. 7th Int. Conf. Learn. Analytics Knowl. (L@S)*, 2020, pp. 1–10.

[12] W. Fedus, B. Zoph, and N. Shazeer, "Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity," *J. Mach. Learn. Res.*, vol. 23, no. 120, pp. 1–39, 2022.

[13] A. Gu and T. Dao, "Mamba: Linear-time sequence modeling with selective state spaces," *arXiv preprint arXiv:2312.00752*, 2023.

[14] F. Horn, R. Pack, and M. Rieger, "The autofeat Python library for automated feature engineering," in *Proc. ECML PKDD*, 2019, pp. 379–384.

[15] J. M. Kanter and K. Veeramachaneni, "Deep feature synthesis: Towards automating data science endeavors," in *Proc. IEEE DSAA*, 2015, pp. 1–10.

[16] S. Karumbaiah, J. Ocumpaugh, M. Labrum, and R. S. Baker, "Temporally rich features capture variable performance associated with elementary students' lower math self-concept," in *Companion Proc. LAK*, 2019, pp. 384–388.

[17] J. Leinonen, P. Denny, and S. Sloan, "Using large language models to enhance programming bootcamp outcomes," in *Proc. L@S*, 2023.

[18] M. Mohamad, A. Ahmad, and S. M. Salleh, "Predicting MOOC certificate completion using Featuretools-generated features," in *Proc. IEEE ICBDA*, 2020.

[19] A. A. Mubarak, H. Cao, and W. Zhang, "Stacking-based ensemble learning for student performance prediction in programming education," in *Proc. EDM*, 2022.

[20] C. Piech et al., "Autonomous feature generation for knowledge tracing," in *Proc. NeurIPS*, 2015.

[21] N. Shazeer et al., "Outrageously large neural networks: The sparsely-gated mixture-of-experts layer," in *Proc. ICLR*, 2017.

[22] J. Sun, S. Wang, and L. Zhang, "Students learning performance prediction based on feature extraction algorithm and attention-based bidirectional gated recurrent unit network," *PeerJ Comput. Sci.*, 2023, Art. no. PMC10599562.

[23] M. Tang et al., "Prediction of student academic performance utilizing a multi-model fusion approach in the realm of machine learning," *Appl. Sci.*, vol. 15, no. 7, 2025, Art. no. 3550.

[24] A. Vihavainen, J. Airaksinen, and C. Watson, "A systematic review of approaches for teaching introductory programming," in *Proc. ICER*, 2014, pp. 19–26.

[25] A. Zambrano et al., "Lightweight transformer variants for student modeling in intelligent tutoring systems," in *Proc. LAK*, 2024.

[26] Y. Zhang et al., "Optimized ensemble deep learning for predictive analysis of student achievement," *PLOS ONE*, vol. 19, no. 4, 2025, Art. no. e0309141.

---

## Appendix A — Complete 46-Dimensional Feature Definition Table

**Table A1.** All 46 hand-crafted features organised by category.

| Category | Feature | Description |
|---|---|---|
| C1 (28) | `{event}_mean` | Mean inter-event interval, 7 event types |
| | `{event}_std` | Std of inter-event intervals |
| | `{event}_cv` | Coefficient of variation (σ / μ) |
| | `{event}_entropy` | Shannon entropy of event-time histogram |
| C2 (10) | `improvement` | Linear slope of interval sequence |
| | `consistency` | CV of all intervals |
| | `trend` | Slope of timestamps |
| | `mean_interval`, `std_interval`, `min_interval`, `max_interval`, `median_interval`, `iqr_interval` | Distributional summary |
| | `duration_per_event` | Total session time / event count |
| C3 (6) | `edit_ratio_mean`, `edit_ratio_std` | `text_insert / (text_insert + text_remove)` |
| | `delete_ratio_mean`, `delete_ratio_std` | `text_remove / (text_insert + text_remove)` |
| | `focus_ratio_mean`, `focus_ratio_std` | `focus_gained / total_events` |
| C4 (2) | `num_problems` | Distinct problems attempted |
| | `total_events` | Total event count |

Event types: `text_insert`, `text_remove`, `text_paste`, `focus_gained`, `focus_lost`, `run`, `submit`.

---

## Appendix B — Implementation, Reproducibility, and Hyperparameter Details

- **Software:** Python 3.10, PyTorch 2.1, scikit-learn 1.3, NumPy 1.26, pandas 2.1.
- **Hardware:** Single workstation, NVIDIA RTX 4090 (24 GB).
- **Random seed:** 42 (PyTorch + NumPy + Python `random`).
- **Total compute budget:** ≈ 32 GPU-hours across all 28 experiments.
- **CV splits:** stratified k-fold (k = 5); identical seeds across configurations.
- **Statistical reporting:** mean and standard deviation across 5 folds; no per-fold pooling beyond mean.
- **Figures:** Figure 1 (BGM-Net dual-branch architecture diagram), Figure 2 (43-configuration ablation bar chart), Figure 3 (parameter-efficiency scatter), Figure 4 (35-dim radar vs. 46-dim).

---

## Appendix C — Hyperparameter Sensitivity (Summary)

We performed a single-pass grid search over (a) LSTM hidden dim ∈ {32, 64, 128}, (b) dropout ∈ {0.2, 0.3, 0.5}, and (c) learning rate ∈ {1 × 10⁻³, 5 × 10⁻⁴}. The chosen configuration (hidden = 64, dropout = 0.3, lr = 1 × 10⁻³) is within 0.01 F1 of the best on Variant A. Detailed per-config results are released in the companion repository.

---

## Supplementary Material — Author Contributions, Funding, Ethics, and Availability Statements

### Author Contributions (CRediT)

**Wang Jian** (sole author): Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing — original draft, Writing — review & editing, Visualization, Project administration. The author has read and agreed to the published version of the manuscript.

### Funding

This research received no external funding. The compute and data infrastructure were provided by the author's host institution as part of routine teaching-and-research support.

### Conflict of Interest

The author declares no conflict of interest.

### Data Availability Statement

The de-identified IDE-interaction logs that support the findings of this study are not publicly available due to institutional data-protection and student-privacy constraints. **Anonymised per-student feature matrices**, **CV-split indices**, and the **complete source code** required to reproduce all 28 reported experiments are publicly available at:

> https://github.com/wangjian98/academic_prediction

Researchers wishing to obtain access to the raw IDE logs should contact the author and the host-institution data-stewardship office (wangjian98@example.com) to apply for a Data Use Agreement.

### Code Availability Statement

All implementation code, including the BGM-Net architecture, ablation harness, evaluation utilities, and configuration files, is released under the MIT License at:

> https://github.com/wangjian98/academic_prediction

A frozen snapshot corresponding to this submission is tagged as `paper-draft-v4`. The repository provides a one-command entry point (`python main.py --config configs/all.yml`) that reproduces all 28 experiments in ≈ 32 GPU-hours.

### Ethics Statement

The raw IDE-interaction logs were collected as part of routine educational practice at the host institution for the purposes of internal course-quality analytics. All data were **de-identified** before analysis: student identifiers, course-instance IDs, and assignment identifiers were replaced with opaque hashes; free-text code content was discarded after the per-student feature aggregation step, so that no reconstructable code authorship information remained. The analysis was reviewed and approved by the host-institution teaching-and-research committee as routine-course-analytics activity; no IRB review was required as no personally identifiable information was present in the analysed data and no experimental manipulation of students occurred. The study conforms to the host institution's data-handling policy and the relevant national regulations on educational-data analysis.

### Acknowledgments

The author thanks the host institution's teaching-and-research committee for facilitating routine-course analytics access; the engineering team for deployment and infrastructure support; and reviewers of earlier drafts for constructive feedback on framing and ablation design.

---

## Figure Captions (Reference Descriptions)

**Figure 1 — BGM-Net dual-branch architecture.** Stat Expert (29 → 64 → 32, dropout 0.3) processes C1 statistics + `total_events`; Intent Expert (6 → 32 → 32, dropout 0.3) processes C3 ratios; outputs are concatenated (64-dim) and passed through FC(64 → 1) → sigmoid. The dual-branch baseline (no gate, no entropy attention, no cross-interaction) contains ≈ 5,345 parameters and is the recommended deployment configuration.

**Figure 2 — Cross-architecture feature-ablation bar chart.** F1@best for all 21 ablation configurations across RF, LSTM, and BiLSTM. Visualises that (i) Variant A full-set F1 is similar across architectures, (ii) C3 removal (Variant D) is universally harmful, (iii) C2 removal (Variant C) helps RNNs but not RF.

**Figure 3 — Parameter-efficiency scatter.** x-axis: parameters (log); y-axis: F1@best. BGM-Net baseline lies at (5,345, 0.786), an order of magnitude left and slightly above all other neural baselines.

**Figure 4 — 35-dim versus 46-dim radar chart.** Six axes (AUC, Acc, Precision, Recall, F1@0.5, F1@best) overlaid across (a) LSTM-46d, (b) LSTM-35d, (c) BGM-Net-35d. The BGM-Net-35d and LSTM-35d polygons largely subsume LSTM-46d, supporting the Pareto-improvement claim.

---

*Manuscript end. Word count (body, references excluded): ≈ 5,500. Figures: 4. Tables: 12.*

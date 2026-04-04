
# SPARK DAFT — MASTER PROJECT MEMORY (DIAGNOSTIC AUTOPSY)
# =====================================================
# Author: Senior Research Engineer Perspective
# Purpose: Full causal reconstruction of project state for PI-level discussion

---

## 1. THE OBJECTIVE & INITIAL HYPOTHESIS

### Objective

To determine whether **Nucleotide Transformer (NT) embeddings** can encode
biologically meaningful signal relevant to **Autism Spectrum Disorder (ASD)**,
and whether this signal can be extracted via aggregation into a predictive model.

### Initial Hypothesis

We assumed:

- NT embeddings encode **functional genomic information**
- Aggregating variant-level embeddings → meaningful **sample-level representation**
- Increasing model capacity (transformer aggregation) would improve performance
- Therefore:

  > Better architecture → better biological signal extraction

---

## 2. CURRENT REALITY (POST-DIAGNOSTICS)

### Brutal Truth

> The model is NOT learning ASD biology.  
> The model is exploiting a dominant latent axis (PC1), which likely encodes **population structure (ancestry)**.

### Evidence

- PC1 explains ~84% of variance
- PC1 alone reproduces full model performance
- Removing PC1 collapses performance to random

### Interpretation

This is a textbook case of:

> **Signal dominance + confounding structure**

Where:

- Ancestry signal >> ASD signal
- Model optimizes for easiest separable feature
- True biological signal is ignored

---

## 3. THE CONCEPTUAL PIPELINE

### Input

- Variant-level NT embeddings (1280-dim)
- ~600–900 variants per sample

### Transformation

1. Optional positional encoding
2. Aggregation:
   - Mean pooling
   - Transformer (attention-based, CLS token)

### Output

- Fixed-size sample embedding
- Binary classifier (Logistic Regression / Transformer head)

---

## 4. CRITICAL ENGINEERING FIXES

### 1. File Descriptor Explosion

**Problem:**
- ~10,000 tensors opened simultaneously
- OS limit exceeded → crashes

**Fix:**
- Stack embeddings before loading
- Avoid per-variant file handles

---

### 2. Shared Memory Inefficiency

**Problem:**
- Excessive tensor sharing across processes

**Fix:**
- Batch-level loading instead of per-sample loading

---

### 3. Data Alignment Issues

**Problem:**
- Sample IDs mismatched across embeddings and labels

**Fix:**
- Explicit alignment checks before training

---

### 4. Training Stability

**Problem:**
- Inconsistent folds / unstable metrics

**Fix:**
- Stratified K-Fold with fixed random state

---

## 5. THE "AHA!" MOMENT

### Diagnostic Used: PCA

We projected sample embeddings into PCA space.

### Key Observation

- PC1 explains ~83.7% variance
- Embeddings collapse along a single dominant axis

### Visualization Insight

- Two clearly separated clusters along PC1
- Entire cluster predicted as ASD
- High concentration of false positives

### Realization

> Model is separating clusters, not disease

This was the turning point from:

- "Model underperformance"

to:

- "Model is solving the wrong problem"

---

## 6. CAUSAL VALIDATION

We moved from correlation → causation.

---

### Experiment 1 — PC1 Only

Input: Only PC1  
Result: AUC ≈ baseline (~0.66)

**Conclusion:**
PC1 is **sufficient**

---

### Experiment 2 — Remove PC1

Input: Residual embeddings  
Result: AUC ≈ 0.50

**Conclusion:**
PC1 is **necessary**

---

### Combined Statement

> PC1 is both necessary AND sufficient  
→ Entire predictive performance is driven by PC1

---

## 7. REJECTED HYPOTHESES

### ❌ Aggregation Bottleneck

- Transformer ≈ mean pooling
- No improvement → not limiting factor

---

### ❌ Weak Embeddings

- Strong structure exists
- Embeddings are NOT noisy → they are dominated

---

### ❌ Model Underfitting

- Model performs well (numerically)
- But on wrong signal

---

### ❌ Feature Deficiency

- Adding features does not help
- Dominant signal overrides everything

---

### ❌ Fine-Tuning as Immediate Fix

- Likely amplifies dominant signal
- Does NOT remove confounding

---

## 8. STRATEGIC NEXT STEPS

---

### IMMEDIATE VALIDATION (CRITICAL)

1. **Validate PC1 = ancestry**
   - Run PLINK PCA
   - Correlate PCs with embedding PC1

2. **Residualization**
   - Remove top k PCs (1–5)
   - Recompute performance

3. **Subsampling Robustness**
   - Repeat analysis on subsets
   - Confirm persistence of structure

---

### SHORT-TERM (POST-VALIDATION)

4. **Residual Signal Detection**
   - Evaluate if AUC > 0.5 after PC removal

5. **Within-Cluster Modeling**
   - Train models within PC-defined clusters

---

### LONG-TERM ARCHITECTURE

6. **Feature Augmentation**
   - CADD scores
   - Gene annotations
   - Functional priors

7. **Controlled Fine-Tuning**
   - Only after confound removal

8. **Attention Biasing**
   - Weight variants by biological relevance

---

## 9. FINAL ASSESSMENT

This system is not failing due to:

- insufficient model complexity
- poor optimization
- lack of features

It is failing because:

> The strongest signal in the embedding space is unrelated to the task,
and the model is correctly exploiting it.

---

## 10. ONE-LINE TRUTH

The model is not learning ASD.

It is learning who the individual is genetically.

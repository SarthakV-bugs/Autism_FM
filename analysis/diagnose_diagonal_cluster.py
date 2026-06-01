"""
diagnose_diagonal_cluster.py
=============================
Diagnoses the diagonal cluster found in sample-level PCA of mean-pooled
NT embeddings. Identifies which samples form the cluster (PC1 < -4),
then cross-references against the SPARK registration CSV to determine
whether the cluster is explained by:
  - Family structure (probands sharing haplotypes by descent)
  - Ancestry outliers (founder population / homogeneous subgroup)
  - Sequencing batch / platform differences
  - Variant count anomalies

Outputs (all saved to ./diagonal_cluster_outputs/):
  1. sample_pca_full.csv          — PC1-10 + label for all 4935 samples
  2. diagonal_cluster_samples.csv — full registration info for cluster members
  3. main_cohort_samples.csv      — full registration info for non-cluster samples
  4. cluster_summary.txt          — printed summary stats
  5. pca_scatter.png              — PC1 vs PC2 coloured by cluster membership
  6. pc1_distribution.png         — PC1 histogram with cluster threshold marked
  7. cluster_label_balance.png    — ASD/control ratio in cluster vs main cohort
  8. variant_count_comparison.png — variant counts cluster vs main cohort
                                    (uses raw H5 offsets, not processed tensors)
"""

import os
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

plt.rcParams["figure.dpi"] = 150
plt.rcParams["figure.figsize"] = (7, 5)

# =============================================================================
# CONFIG — edit these paths if needed
# =============================================================================
SAMPLE_EMB_FILE  = "/mnt/data/shyam/sarthak/SPARK_DAFT/transformer_runs/sample_transformer_Aggr_1024.h5"
REGISTRATION_CSV = "/mnt/data/shyam/sarthak/SPARK_DAFT/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv"
RAW_EMB_FILE     = "/mnt/data/shyam/sarthak/SPARK_DAFT/embeddings_flank1024/embeddings_flank1024_subset5k_merged.h5"

# Threshold from PCA memory — adjust if your PC1 axis is scaled differently
PC1_CLUSTER_THRESHOLD = -4.0

N_PCA_COMPONENTS = 10

OUTPUT_DIR = "diagonal_cluster_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# STEP 1 — Load sample-level embeddings (identical to base_classifier.py)
# =============================================================================
print("[1/6] Loading sample embeddings...")

with h5py.File(SAMPLE_EMB_FILE, "r") as f:
    print("  H5 keys:", list(f.keys()))
    X          = f["representations"][:]   # (N, 1280)
    sample_ids = f["sample_ids"][:]

sample_ids = [
    sid.decode("utf-8") if isinstance(sid, (bytes, np.bytes_)) else str(sid)
    for sid in sample_ids
]
sample_ids = np.array([sid.replace(".gvcf", "") for sid in sample_ids])

print(f"  Loaded X: {X.shape}, samples: {len(sample_ids)}")
assert not np.isnan(X).any(), "NaNs found in embeddings — check extract.py"

# =============================================================================
# STEP 2 — Load labels + registration (keep ALL columns for downstream lookup)
# =============================================================================
print("[2/6] Loading registration CSV...")

reg = pd.read_csv(REGISTRATION_CSV, low_memory=False)
print(f"  Registration shape: {reg.shape}")
print(f"  Columns: {list(reg.columns)}")

# Build label dict (same as base_classifier.py)
labels_df = reg[["subject_sp_id", "asd"]].copy()
labels_df["ASD"] = labels_df["asd"].astype(int)
label_dict = {
    str(k): int(v)
    for k, v in zip(labels_df["subject_sp_id"], labels_df["ASD"])
}

# Align X and y
valid_idx  = [i for i, sid in enumerate(sample_ids) if sid in label_dict]
X          = X[valid_idx]
sample_ids = sample_ids[valid_idx]
y          = np.array([label_dict[sid] for sid in sample_ids])

print(f"  Final aligned samples: {len(y)}  (ASD={y.sum()}, Control={(y==0).sum()})")

# =============================================================================
# STEP 3 — PCA on sample-level embeddings
# =============================================================================
print("[3/6] Running PCA...")

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca      = PCA(n_components=N_PCA_COMPONENTS, random_state=42)
X_pca    = pca.fit_transform(X_scaled)   # (N, 10)

print("  Explained variance ratio (PC1–5):",
      [f"{v:.3f}" for v in pca.explained_variance_ratio_[:5]])

# Save full PCA table
pca_cols = [f"pc{i+1}" for i in range(N_PCA_COMPONENTS)]
pca_df   = pd.DataFrame(X_pca, columns=pca_cols)
pca_df.insert(0, "sample_id", sample_ids)
pca_df.insert(1, "label",     y)
pca_df.to_csv(os.path.join(OUTPUT_DIR, "sample_pca_full.csv"), index=False)
print("  Saved: sample_pca_full.csv")

# =============================================================================
# STEP 4 — Identify diagonal cluster
# =============================================================================
print(f"[4/6] Identifying cluster (PC1 < {PC1_CLUSTER_THRESHOLD})...")

cluster_mask  = X_pca[:, 0] < PC1_CLUSTER_THRESHOLD
main_mask     = ~cluster_mask
n_cluster     = cluster_mask.sum()
n_main        = main_mask.sum()

print(f"  Cluster size : {n_cluster} samples")
print(f"  Main cohort  : {n_main} samples")
print(f"  Cluster ASD  : {y[cluster_mask].sum()} / {n_cluster} "
      f"({100*y[cluster_mask].mean():.1f}%)")
print(f"  Main ASD     : {y[main_mask].sum()} / {n_main} "
      f"({100*y[main_mask].mean():.1f}%)")

# Cross-reference with registration CSV
cluster_ids = sample_ids[cluster_mask]
main_ids    = sample_ids[main_mask]

# Merge cluster samples with FULL registration info
cluster_reg = reg[reg["subject_sp_id"].astype(str).isin(cluster_ids)].copy()
main_reg    = reg[reg["subject_sp_id"].astype(str).isin(main_ids)].copy()

# Add PC1/PC2 values for convenience
pc_lookup = pd.DataFrame({
    "subject_sp_id": sample_ids,
    "pc1": X_pca[:, 0],
    "pc2": X_pca[:, 1],
    "label": y
})
pc_lookup["subject_sp_id"] = pc_lookup["subject_sp_id"].astype(str)

cluster_reg = cluster_reg.merge(pc_lookup, on="subject_sp_id", how="left")
main_reg    = main_reg.merge(pc_lookup, on="subject_sp_id", how="left")

cluster_reg.to_csv(os.path.join(OUTPUT_DIR, "diagonal_cluster_samples.csv"), index=False)
main_reg.to_csv(os.path.join(OUTPUT_DIR, "main_cohort_samples.csv"),    index=False)
print("  Saved: diagonal_cluster_samples.csv, main_cohort_samples.csv")

# =============================================================================
# STEP 5 — Variant count comparison using raw H5 offsets (ground truth counts)
# =============================================================================
print("[5/6] Loading raw variant counts from H5 offsets...")

try:
    with h5py.File(RAW_EMB_FILE, "r") as f:
        raw_sample_ids = f["index/sample_ids"][:]
        raw_offsets    = f["index/sample_offsets"][:]

    raw_sample_ids = [
        sid.decode("utf-8") if isinstance(sid, (bytes, np.bytes_)) else str(sid)
        for sid in raw_sample_ids
    ]
    raw_sample_ids = [sid.replace(".gvcf", "") for sid in raw_sample_ids]

    raw_count_dict = {
        sid: int(raw_offsets[i+1] - raw_offsets[i])
        for i, sid in enumerate(raw_sample_ids)
    }

    # Map counts onto aligned sample_ids
    variant_counts = np.array([
        raw_count_dict.get(sid, np.nan) for sid in sample_ids
    ])

    cluster_counts = variant_counts[cluster_mask]
    main_counts    = variant_counts[main_mask]

    # Remove NaNs (samples not in raw H5)
    cluster_counts = cluster_counts[~np.isnan(cluster_counts)]
    main_counts    = main_counts[~np.isnan(main_counts)]

    print(f"  Cluster variant counts — mean: {cluster_counts.mean():.1f}, "
          f"std: {cluster_counts.std():.1f}, "
          f"min: {cluster_counts.min():.0f}, max: {cluster_counts.max():.0f}")
    print(f"  Main variant counts    — mean: {main_counts.mean():.1f}, "
          f"std: {main_counts.std():.1f}, "
          f"min: {main_counts.min():.0f}, max: {main_counts.max():.0f}")

    has_variant_counts = True

except Exception as e:
    print(f"  WARNING: Could not load raw H5 ({e}) — skipping variant count plot")
    has_variant_counts = False

# =============================================================================
# STEP 6 — Family / ancestry breakdown for cluster
# =============================================================================
print("[6/6] Family structure analysis...")

# Columns that may exist in registration CSV — check gracefully
def check_col(df, col):
    return col if col in df.columns else None

rel_col      = check_col(reg, "relationship")
proband_col  = check_col(reg, "proband")
family_col   = check_col(reg, "family_sf_id")
ancestry_col = check_col(reg, "ancestry") or check_col(reg, "predicted_ancestry")
batch_col    = check_col(reg, "batch") or check_col(reg, "sequencing_batch")

summary_lines = []
summary_lines.append("=" * 60)
summary_lines.append("DIAGONAL CLUSTER DIAGNOSTIC SUMMARY")
summary_lines.append("=" * 60)
summary_lines.append(f"PC1 threshold       : {PC1_CLUSTER_THRESHOLD}")
summary_lines.append(f"Cluster size        : {n_cluster} samples")
summary_lines.append(f"Main cohort size    : {n_main} samples")
summary_lines.append(f"Cluster ASD rate    : {100*y[cluster_mask].mean():.1f}%")
summary_lines.append(f"Main cohort ASD rate: {100*y[main_mask].mean():.1f}%")
summary_lines.append("")

for col, label_str in [
    (rel_col,      "Relationship breakdown (cluster)"),
    (proband_col,  "Proband status (cluster)"),
    (ancestry_col, "Ancestry (cluster)"),
    (batch_col,    "Sequencing batch (cluster)"),
]:
    if col:
        summary_lines.append(f"--- {label_str} ---")
        vc = cluster_reg[col].value_counts(dropna=False)
        for val, cnt in vc.items():
            summary_lines.append(f"  {val}: {cnt}")
        summary_lines.append("")

if family_col:
    n_unique_families_cluster = cluster_reg[family_col].nunique()
    n_unique_families_main    = main_reg[family_col].nunique()
    avg_fam_size_cluster = (
        cluster_reg.groupby(family_col).size().mean()
        if n_unique_families_cluster > 0 else 0
    )
    summary_lines.append("--- Family structure ---")
    summary_lines.append(f"  Unique families in cluster : {n_unique_families_cluster}")
    summary_lines.append(f"  Unique families in main    : {n_unique_families_main}")
    summary_lines.append(f"  Avg cluster family size    : {avg_fam_size_cluster:.2f}")
    summary_lines.append("")

if has_variant_counts:
    summary_lines.append("--- Variant counts ---")
    summary_lines.append(f"  Cluster: {cluster_counts.mean():.1f} ± {cluster_counts.std():.1f}")
    summary_lines.append(f"  Main   : {main_counts.mean():.1f} ± {main_counts.std():.1f}")
    summary_lines.append("")

summary_text = "\n".join(summary_lines)
print("\n" + summary_text)

with open(os.path.join(OUTPUT_DIR, "cluster_summary.txt"), "w") as fh:
    fh.write(summary_text)
print("  Saved: cluster_summary.txt")

# =============================================================================
# PLOTS
# =============================================================================
print("\n[PLOTS] Generating visualisations...")

# --- Plot 1: PC1 vs PC2 scatter coloured by cluster membership ---
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(X_pca[main_mask, 0],    X_pca[main_mask, 1],
           c="#1d9e75", alpha=0.35, s=8, label=f"Main cohort (n={n_main})")
ax.scatter(X_pca[cluster_mask, 0], X_pca[cluster_mask, 1],
           c="#d85a30", alpha=0.7,  s=14, label=f"Diagonal cluster (n={n_cluster})")
ax.axvline(PC1_CLUSTER_THRESHOLD, color="gray", linestyle="--", linewidth=1, alpha=0.7)
ax.set_xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}% var)")
ax.set_ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}% var)")
ax.set_title("Sample-level PCA — diagonal cluster highlighted")
ax.legend(markerscale=2, fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "pca_scatter.png"))
plt.close()

# --- Plot 2: PC1 distribution with threshold ---
fig, ax = plt.subplots()
ax.hist(X_pca[main_mask, 0],    bins=60, alpha=0.6, color="#1d9e75",
        label=f"Main cohort (n={n_main})",  density=True)
ax.hist(X_pca[cluster_mask, 0], bins=20, alpha=0.8, color="#d85a30",
        label=f"Cluster (n={n_cluster})", density=True)
ax.axvline(PC1_CLUSTER_THRESHOLD, color="gray", linestyle="--", linewidth=1.2)
ax.set_xlabel("PC1 value")
ax.set_ylabel("Density")
ax.set_title("PC1 distribution — cluster vs main cohort")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "pc1_distribution.png"))
plt.close()

# --- Plot 3: ASD/control balance cluster vs main ---
fig, axes = plt.subplots(1, 2, figsize=(7, 4))
for ax, mask, title in [
    (axes[0], cluster_mask, f"Cluster\n(n={n_cluster})"),
    (axes[1], main_mask,    f"Main cohort\n(n={n_main})"),
]:
    counts = pd.Series(y[mask]).map({0: "Control", 1: "ASD"}).value_counts()
    ax.bar(counts.index, counts.values,
           color=["#1d9e75", "#d85a30"], alpha=0.85, edgecolor="white")
    ax.set_title(title, fontsize=10)
    ax.set_ylabel("Count")
    for bar, val in zip(ax.patches, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                str(val), ha="center", va="bottom", fontsize=9)
fig.suptitle("ASD / Control balance", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "cluster_label_balance.png"))
plt.close()

# --- Plot 4: Variant count distributions (if available) ---
if has_variant_counts:
    fig, ax = plt.subplots()
    ax.hist(main_counts,    bins=40, alpha=0.6, color="#1d9e75",
            label=f"Main cohort (μ={main_counts.mean():.0f})",    density=True)
    ax.hist(cluster_counts, bins=20, alpha=0.8, color="#d85a30",
            label=f"Cluster (μ={cluster_counts.mean():.0f})", density=True)
    ax.set_xlabel("Variant count (true, from H5 offsets)")
    ax.set_ylabel("Density")
    ax.set_title("True variant count distribution")
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "variant_count_comparison.png"))
    plt.close()

# --- Plot 5: PC1 vs PC2 coloured by ASD label (for reference) ---
fig, ax = plt.subplots(figsize=(7, 6))
for label_val, color, name in [(0, "#1d9e75", "Control"), (1, "#d85a30", "ASD")]:
    mask_l = y == label_val
    ax.scatter(X_pca[mask_l, 0], X_pca[mask_l, 1],
               c=color, alpha=0.3, s=7, label=f"{name} (n={mask_l.sum()})")
ax.axvline(PC1_CLUSTER_THRESHOLD, color="gray", linestyle="--", linewidth=1, alpha=0.7)
ax.set_xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}% var)")
ax.set_ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}% var)")
ax.set_title("Sample-level PCA — coloured by ASD label")
ax.legend(markerscale=2, fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "pca_scatter_by_label.png"))
plt.close()

print(f"\n[DONE] All outputs saved to: {OUTPUT_DIR}/")
print("Files:")
for f in sorted(os.listdir(OUTPUT_DIR)):
    print(f"  {f}")

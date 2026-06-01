# """basic python file to run PCA on the embeddings and save outputs for later plotting in R or Python. Also includes some quick checks for clusters and FP distribution."""

# import numpy as np
# import pandas as pd
# import os
# import h5py
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.decomposition import PCA

# # =========================
# # CONFIG
# # =========================
# embedding_file = "/mnt/data/shyam/sarthak/SPARK_DAFT/transformer_runs_256_apr_08/sample_transformer_Aggr_256_5k.h5"
# labels_file = "/mnt/data/shyam/sarthak/SPARK_DAFT/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv"

# # Optional: saved predictions file
# #preds_file = "/mnt/data/shyam/sarthak/SPARK_DAFT/transformer_aggr_1024_plots/sample_transformer_Aggr_1024.csv"

# output_dir = "256_flank_pca_plots_15_Apr_2024"
# os.makedirs(output_dir, exist_ok=True)

# # =========================
# # LOAD EMBEDDINGS
# # =========================
# print("[INFO] Loading embeddings...")

# with h5py.File(embedding_file, "r") as f:
#     X = f["representations"][:]
#     sample_ids = f["sample_ids"][:]

# sample_ids = [
#     sid.decode("utf-8") if isinstance(sid, (bytes, np.bytes_)) else str(sid)
#     for sid in sample_ids
# ]
# sample_ids = np.array([sid.replace(".gvcf", "") for sid in sample_ids])

# print("X shape:", X.shape)

# # =========================
# # LOAD LABELS
# # =========================
# print("[INFO] Loading labels...")

# reg = pd.read_csv(labels_file, low_memory=False)

# labels_df = reg[['subject_sp_id', 'asd']].copy()
# labels_df["ASD"] = labels_df["asd"].astype(int)

# label_dict = dict(zip(labels_df["subject_sp_id"], labels_df["ASD"]))

# # Align
# valid_idx = [i for i, sid in enumerate(sample_ids) if sid in label_dict]

# X = X[valid_idx]
# sample_ids = sample_ids[valid_idx]
# y = np.array([label_dict[sid] for sid in sample_ids])

# print("Final samples:", len(y))

# # =========================
# # LOAD PREDICTIONS
# # =========================
# print("[INFO] Loading predictions...")

# preds_df = pd.read_csv(preds_file)

# # Ensure alignment
# preds_df = preds_df.set_index("sample_id")
# preds_df = preds_df.loc[sample_ids]

# all_preds = preds_df["pred"].values
# all_true = preds_df["true"].values

# # False positive mask
# fp_mask = (all_preds == 1) & (all_true == 0)

# print("Total FP:", fp_mask.sum())

# # =========================
# # PCA
# # =========================
# print("[INFO] Running PCA...")

# pca = PCA(n_components=2)
# X_pca = pca.fit_transform(X)

# print("Explained variance:", pca.explained_variance_ratio_)


# # =========================
# # SAVE PCA OUTPUT (IMPORTANT)
# # =========================
# print("[INFO] Saving PCA outputs...")

# pca_df = pd.DataFrame({
#     "sample_id": sample_ids,
#     "PC1": X_pca[:, 0],
#     "PC2": X_pca[:, 1],
#     "label": y,
#     "pred": all_preds,
#     "true": all_true,
#     "is_fp": fp_mask.astype(int)
# })

# pca_df.to_csv(os.path.join(output_dir, "pca_embeddings.csv"), index=False)

# # Optional: also save numpy version (faster reload)
# np.save(os.path.join(output_dir, "X_pca.npy"), X_pca)

# print("[INFO] PCA embeddings saved!")


# # =========================
# # QUICK DIAGONAL CHECK
# # =========================
# threshold = -4
# diag_mask = X_pca[:, 0] < threshold

# print("\n=== DIAGONAL CLUSTER CHECK ===")
# print("Total in cluster:", diag_mask.sum())

# print("Label distribution:")
# print(pd.Series(y[diag_mask]).value_counts())

# print("False positives in cluster:", fp_mask[diag_mask].sum())


# # =========================
# # PLOT 1: Scatter
# # =========================
# plt.figure(figsize=(8, 6))

# plt.scatter(X_pca[y == 0, 0], X_pca[y == 0, 1],
#             alpha=0.3, label="Control", s=10)

# plt.scatter(X_pca[y == 1, 0], X_pca[y == 1, 1],
#             alpha=0.3, label="ASD", s=10)

# plt.scatter(X_pca[fp_mask, 0], X_pca[fp_mask, 1],
#             color="red", label="False Positives", s=20)

# plt.xlabel("PC1")
# plt.ylabel("PC2")
# plt.title("PCA with False Positives Highlighted")
# plt.legend()
# plt.grid()

# plt.savefig(os.path.join(output_dir, "pca_fp_scatter.png"))
# plt.close()

# # =========================
# # PLOT 2: Density + FP
# # =========================
# plt.figure(figsize=(8, 6))

# sns.kdeplot(
#     x=X_pca[y == 1, 0],
#     y=X_pca[y == 1, 1],
#     cmap="Reds",
#     fill=True,
#     alpha=0.4
# )

# sns.kdeplot(
#     x=X_pca[y == 0, 0],
#     y=X_pca[y == 0, 1],
#     cmap="Blues",
#     fill=True,
#     alpha=0.4
# )

# plt.scatter(X_pca[fp_mask, 0], X_pca[fp_mask, 1],
#             color="black", s=10, label="FP")

# plt.title("PCA Density + False Positives")
# plt.legend()

# plt.savefig(os.path.join(output_dir, "pca_density_fp.png"))
# plt.close()

# print("[INFO] PCA plots saved in:", output_dir)



"""
PCA analysis on embeddings with optional predictions file.
If no preds_file is given, generates predictions via cross-validated
logistic regression on the embeddings directly.
"""

import numpy as np
import pandas as pd
import os
import h5py
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression          # FIXED: added
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # FIXED: added
from sklearn.preprocessing import StandardScaler            # FIXED: added

# =========================
# CONFIG
# =========================
embedding_file = "/mnt/data/shyam/sarthak/SPARK_DAFT/embeddings/embeddings_flank512/sample_mean_aggr_flank512_5k.npz"
labels_file    = "/mnt/data/shyam/sarthak/SPARK_DAFT/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv"

preds_file = None  # FIXED: set to None to auto-generate, or give a path string

output_dir = "512_flank_mean_pca_plots_15_Apr_2024"
os.makedirs(output_dir, exist_ok=True)

# # =========================
# # LOAD EMBEDDINGS
# # =========================
# print("[INFO] Loading embeddings...")
# with h5py.File(embedding_file, "r") as f:
#     X = f["representations"][:]
#     sample_ids = f["sample_ids"][:]

# sample_ids = [
#     sid.decode("utf-8") if isinstance(sid, (bytes, np.bytes_)) else str(sid)
#     for sid in sample_ids
# ]
# sample_ids = np.array([sid.replace(".gvcf", "") for sid in sample_ids])
# print("X shape:", X.shape)


# =========================
# LOAD EMBEDDINGS
# =========================
print("[INFO] Loading embeddings...")

# Load the .npz archive
data = np.load(embedding_file, allow_pickle=True)

# List available keys if you're unsure: print(data.files)
X = data["X"]
sample_ids = data["sample_ids"]

# Ensure they are numpy arrays (sometimes required for slicing)
X = np.array(X)
sample_ids = np.array(sample_ids)

sample_ids = [
    sid.decode("utf-8") if isinstance(sid, (bytes, np.bytes_)) else str(sid)
    for sid in sample_ids
]
sample_ids = np.array([sid.replace(".gvcf", "") for sid in sample_ids])
print("X shape:", X.shape)

# =========================
# LOAD LABELS
# =========================
print("[INFO] Loading labels...")
reg = pd.read_csv(labels_file, low_memory=False)
labels_df = reg[['subject_sp_id', 'asd']].copy()
labels_df["ASD"] = labels_df["asd"].astype(int)
label_dict = dict(zip(labels_df["subject_sp_id"], labels_df["ASD"]))

valid_idx  = [i for i, sid in enumerate(sample_ids) if sid in label_dict]
X          = X[valid_idx]
sample_ids = sample_ids[valid_idx]
y          = np.array([label_dict[sid] for sid in sample_ids])
print("Final samples:", len(y))

# =========================
# LOAD OR GENERATE PREDICTIONS  # FIXED: whole block is new
# =========================
if preds_file is not None:
    print("[INFO] Loading predictions from file...")
    preds_df   = pd.read_csv(preds_file).set_index("sample_id").loc[sample_ids]
    all_preds  = preds_df["pred"].values
    all_probs  = preds_df["prob"].values if "prob" in preds_df.columns else all_preds.astype(float)
    all_true   = preds_df["true"].values
else:
    print("[INFO] No preds_file given — generating predictions via 5-fold CV logistic regression...")
    scaler    = StandardScaler()
    X_scaled  = scaler.fit_transform(X)
    cv        = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_probs = cross_val_predict(
        LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs"),
        X_scaled, y, cv=cv, method="predict_proba"
    )[:, 1]
    all_preds = (all_probs >= 0.5).astype(int)
    all_true  = y
    print(f"[INFO] CV predictions done — positive rate: {all_preds.mean():.3f}")

fp_mask = (all_preds == 1) & (all_true == 0)
print("Total FP:", fp_mask.sum())

# =========================
# PCA
# =========================
print("[INFO] Running PCA...")
pca   = PCA(n_components=10)            # FIXED: use 10 PCs, not just 2
X_pca = pca.fit_transform(X)
print("Explained variance (PC1–5):", np.round(pca.explained_variance_ratio_[:5] * 100, 2))

# =========================
# SAVE PCA OUTPUT
# =========================
print("[INFO] Saving PCA outputs...")
pca_df = pd.DataFrame(
    X_pca[:, :10],
    columns=[f"PC{i+1}" for i in range(10)]
)
pca_df.insert(0, "sample_id", sample_ids)
pca_df["label"] = y
pca_df["pred"]  = all_preds
pca_df["prob"]  = all_probs          # FIXED: save probability too, not just hard pred
pca_df["true"]  = all_true
pca_df["is_fp"] = fp_mask.astype(int)

pca_df.to_csv(os.path.join(output_dir, "pca_embeddings.csv"), index=False)
np.save(os.path.join(output_dir, "X_pca.npy"), X_pca)
print("[INFO] PCA embeddings saved!")

# =========================
# QUICK DIAGONAL CHECK
# =========================
threshold  = -4
diag_mask  = X_pca[:, 0] < threshold
print("\n=== DIAGONAL CLUSTER CHECK ===")
print("Total in cluster:", diag_mask.sum())
print("Label distribution:\n", pd.Series(y[diag_mask]).value_counts().to_string())
print("False positives in cluster:", fp_mask[diag_mask].sum())

# =========================
# QUICK PC1 CORRELATION CHECK  # FIXED: new block
# =========================
from scipy.stats import pearsonr
r, p = pearsonr(X_pca[:, 0], all_probs)
print(f"\n=== PC1 CONFOUND CHECK ===")
print(f"r(PC1, prob) = {r:.3f}  p = {p:.2e}")
if abs(r) > 0.5:
    print("WARNING: Strong PC1-probability correlation — likely confounded")

# =========================
# PLOT 1: Scatter
# =========================
plt.figure(figsize=(8, 6))
plt.scatter(X_pca[y == 0, 0], X_pca[y == 0, 1], alpha=0.3, label="Control", s=10)
plt.scatter(X_pca[y == 1, 0], X_pca[y == 1, 1], alpha=0.3, label="ASD", s=10)
plt.scatter(X_pca[fp_mask, 0], X_pca[fp_mask, 1], color="red", label="False Positives", s=20)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA with False Positives Highlighted")
plt.legend()
plt.grid()
plt.tight_layout()                    # FIXED: prevents label clipping
plt.savefig(os.path.join(output_dir, "pca_fp_scatter.png"), dpi=150)
plt.close()

# =========================
# PLOT 2: Density + FP
# =========================
plt.figure(figsize=(8, 6))
sns.kdeplot(x=X_pca[y == 1, 0], y=X_pca[y == 1, 1], cmap="Reds",  fill=True, alpha=0.4)
sns.kdeplot(x=X_pca[y == 0, 0], y=X_pca[y == 0, 1], cmap="Blues", fill=True, alpha=0.4)
plt.scatter(X_pca[fp_mask, 0], X_pca[fp_mask, 1], color="black", s=10, label="FP")
plt.title("PCA Density + False Positives")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "pca_density_fp.png"), dpi=150)
plt.close()

# =========================
# PLOT 3: PC1 probability histogram  # FIXED: new diagnostic plot
# =========================
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].scatter(X_pca[:, 0], all_probs, c=y, cmap="coolwarm", alpha=0.3, s=5)
axes[0].set_xlabel("PC1")
axes[0].set_ylabel("Predicted Probability")
axes[0].set_title(f"PC1 vs Prob  (r={r:.3f})")
axes[0].axhline(0.5, linestyle="--", color="gray")
axes[1].hist(X_pca[fp_mask, 0], bins=40, color="red",  alpha=0.6, label="FP")
axes[1].hist(X_pca[~fp_mask, 0], bins=40, color="blue", alpha=0.3, label="Non-FP")
axes[1].set_xlabel("PC1")
axes[1].set_title("PC1 distribution: FP vs Non-FP")
axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "pc1_prob_diagnostic.png"), dpi=150)
plt.close()

print("[INFO] All plots saved in:", output_dir)
"""Base classifier for 5k samples to predict autism vs no autism
   — with embedding-space PCA covariates to control for population stratification
"""

import numpy as np
import pandas as pd
import os

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from sklearn.metrics import precision_recall_curve, auc
from sklearn.metrics import confusion_matrix
from collections import defaultdict

import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams["figure.dpi"] = 150

# ============================================================
# CONFIG
# ============================================================

# How many embedding PCs to use as ancestry covariates.
# PC1 = 83.7% (ancestry/sex axis), PC2 = 10.9%.
# Start with 5 — captures the dominant structure without overfitting.
N_ANCESTRY_PCS = 5

output_dir = "transformer_aggr_1024_ancestry_plots"
os.makedirs(output_dir, exist_ok=True)

# ============================================================
# LOAD SAMPLE EMBEDDINGS  (unchanged from base_classifier.py)
# ============================================================
file = "/mnt/data/shyam/sarthak/SPARK_DAFT/transformer_runs/sample_transformer_Aggr_1024.h5"
file_name   = os.path.basename(file)
output_name = file_name.replace(".h5", "_ancestry_corrected.csv")
save_path   = os.path.join(output_dir, output_name)

print(f"[INFO] Loading sample embeddings: {file_name}")

ext = os.path.splitext(file)[1]

if ext == ".npz":
    data       = np.load(file, allow_pickle=True)
    X          = data["X"]
    sample_ids = data["sample_ids"]

elif ext in [".h5", ".hdf5"]:
    import h5py
    with h5py.File(file, "r") as f:
        print("Available keys:", list(f.keys()))
        X          = f["representations"][:]
        sample_ids = f["sample_ids"][:]
else:
    raise ValueError(f"Unsupported file format: {ext}")

sample_ids = [
    sid.decode("utf-8") if isinstance(sid, (bytes, np.bytes_)) else str(sid)
    for sid in sample_ids
]
sample_ids = np.array([sid.replace(".gvcf", "") for sid in sample_ids])

print("X shape:", X.shape)
print("Nan count:", np.isnan(X).sum())

# ============================================================
# LOAD LABELS  (unchanged)
# ============================================================
print("[INFO] Loading labels...")

reg = pd.read_csv(
    "/mnt/data/shyam/sarthak/SPARK_DAFT/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv"
)
labels_df      = reg[['subject_sp_id', 'asd']].copy()
labels_df["ASD"] = labels_df["asd"].astype(int)
label_dict     = {
    str(k): int(v)
    for k, v in zip(labels_df["subject_sp_id"], labels_df["ASD"])
}

valid_idx  = [i for i, sid in enumerate(sample_ids) if sid in label_dict]
X          = X[valid_idx]
sample_ids = sample_ids[valid_idx]
y          = np.array([label_dict[sid] for sid in sample_ids])

print(f"Final samples: {len(y)}  ASD={y.sum()}  Control={(y==0).sum()}")

assert len(X) == len(y)
assert not np.isnan(X).any()
print("Data OK")

# ============================================================
# COMPUTE ANCESTRY PCs FROM EMBEDDING SPACE
# — done on the FULL dataset before any CV split so the axes
#   are stable. This is standard practice (same as using
#   pre-computed GWAS ancestry PCs).
# ============================================================
print(f"\n[INFO] Computing {N_ANCESTRY_PCS} ancestry PCs from embedding space...")

embedding_scaler = StandardScaler()
X_scaled         = embedding_scaler.fit_transform(X)

ancestry_pca     = PCA(n_components=N_ANCESTRY_PCS, random_state=42)
ancestry_pcs     = ancestry_pca.fit_transform(X_scaled)   # (4935, N_ANCESTRY_PCS)

print("Explained variance per PC:")
for i, v in enumerate(ancestry_pca.explained_variance_ratio_):
    print(f"  PC{i+1}: {100*v:.2f}%")

# Save PCs alongside sample IDs for reference
pc_df = pd.DataFrame(
    ancestry_pcs,
    columns=[f"anc_pc{i+1}" for i in range(N_ANCESTRY_PCS)]
)
pc_df.insert(0, "sample_id", sample_ids)
pc_df.insert(1, "label", y)
pc_df.to_csv(os.path.join(output_dir, "ancestry_pcs.csv"), index=False)
print(f"  Saved ancestry PCs → {output_dir}/ancestry_pcs.csv")

# ============================================================
# BUILD X_combined: original embeddings + ancestry PCs
# The classifier now sees both the biological signal AND the
# confound explicitly, so it can learn to separate them.
# ============================================================
X_combined = np.hstack([X, ancestry_pcs])   # (4935, 1280 + N_ANCESTRY_PCS)
print(f"\n[INFO] X_combined shape: {X_combined.shape}")
print(f"         (original 1280 dims + {N_ANCESTRY_PCS} ancestry PC covariates)")

# ============================================================
# MODEL TRAINING — 5-fold CV  (same as base_classifier.py)
# Only change: pipe now fits on X_combined instead of X
# ============================================================
print("\n[INFO] Training model...")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

accs, aucs, f1s = [], [], []

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(
        max_iter=10000,
        class_weight="balanced"
    ))
])

all_probs  = []
all_true   = []
all_preds  = []
fp_ratios  = []
fp_tracker       = defaultdict(int)
fp_probs_tracker = defaultdict(list)

for fold, (train_idx, test_idx) in enumerate(skf.split(X_combined, y), 1):

    X_train, X_test = X_combined[train_idx], X_combined[test_idx]
    y_train, y_test = y[train_idx],           y[test_idx]

    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    fp_mask    = (y_pred == 1) & (y_test == 0)
    fp_indices = np.where(fp_mask)[0]

    for idx in fp_indices:
        global_idx = test_idx[idx]
        sid        = sample_ids[global_idx]
        fp_tracker[sid]       += 1
        fp_probs_tracker[sid].append(y_prob[idx])

    fp_probs_fold  = y_prob[fp_mask]
    threshold_50   = np.percentile(y_prob, 50)
    high_conf_fp   = np.sum(fp_probs_fold >= threshold_50)
    total_fp       = len(fp_probs_fold)
    ratio          = high_conf_fp / total_fp if total_fp > 0 else 0

    fp_ratios.append(ratio)
    accs.append(accuracy_score(y_test, y_pred))
    aucs.append(roc_auc_score(y_test, y_prob))
    f1s.append(f1_score(y_test, y_pred))

    all_probs.extend(y_prob)
    all_true.extend(y_test)
    all_preds.extend(y_pred)

    print(
        f"Fold {fold} | "
        f"Acc={accs[-1]:.3f} | "
        f"AUC={aucs[-1]:.3f} | "
        f"F1={f1s[-1]:.3f} | "
        f"FP conf ratio={ratio:.3f}"
    )

# ============================================================
# RESULTS
# ============================================================
print("\n=== Mean CV Performance (with ancestry correction) ===")
print(f"Accuracy : {np.mean(accs):.3f} ± {np.std(accs):.3f}")
print(f"ROC-AUC  : {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
print(f"F1-score : {np.mean(f1s):.3f} ± {np.std(f1s):.3f}")
print(f"\nBaseline (no correction): AUC = 0.666 ± 0.014")
print(f"Delta AUC: {np.mean(aucs) - 0.666:+.3f}")

print("\n[INFO] Analyzing False Positive Consistency...")
fp_summary = [
    (sid, count, np.mean(fp_probs_tracker[sid]))
    for sid, count in fp_tracker.items()
]
fp_df = pd.DataFrame(fp_summary, columns=["sample_id", "fp_count", "avg_prob"])
fp_df = fp_df.sort_values("fp_count", ascending=False)
print("Top FP samples:\n", fp_df.head(10))
fp_df.to_csv(os.path.join(output_dir, "fp_analysis.csv"), index=False)

always_fp = fp_df[fp_df["fp_count"] == 5]
print("\nSamples FP in ALL folds:", len(always_fp))
always_fp.to_csv(os.path.join(output_dir, "always_fp_samples.csv"), index=False)

# Save predictions
pred_df = pd.DataFrame({
    "sample_id": sample_ids,
    "true":      all_true,
    "pred":      all_preds,
    "prob":      all_probs
})
pred_df.to_csv(save_path, index=False)
print(f"[INFO] Predictions saved to: {save_path}")

# ============================================================
# CLUSTER-LEVEL ANALYSIS
# Check if the diagonal cluster FP rate improved
# ============================================================
print("\n[INFO] Cluster vs main cohort performance...")

pca_full = pd.read_csv("diagonal_cluster_outputs/sample_pca_full.csv")
pca_full["sample_id"] = pca_full["sample_id"].astype(str)

pred_df["sample_id"] = pred_df["sample_id"].astype(str)
merged = pred_df.merge(pca_full[["sample_id", "pc1"]], on="sample_id", how="left")

cluster_mask = merged["pc1"] < -4.0
main_mask    = ~cluster_mask

for name, mask in [("Cluster (PC1 < -4)", cluster_mask), ("Main cohort", main_mask)]:
    sub = merged[mask]
    if len(sub) == 0:
        continue
    sub_ctrl = sub[sub["true"] == 0]
    fp_rate  = (sub_ctrl["pred"] == 1).mean() if len(sub_ctrl) > 0 else 0
    try:
        sub_auc = roc_auc_score(sub["true"], sub["prob"])
    except Exception:
        sub_auc = float("nan")
    print(f"  {name}: n={len(sub)}, AUC={sub_auc:.3f}, control FP rate={fp_rate:.3f}")

# ============================================================
# PLOTS
# ============================================================
all_probs_arr = np.array(all_probs)
all_true_arr  = np.array(all_true)
all_preds_arr = np.array(all_preds)

# 1) Probability distributions
plt.figure()
sns.kdeplot(all_probs_arr[all_true_arr == 0], label="Control")
sns.kdeplot(all_probs_arr[all_true_arr == 1], label="ASD")
plt.xlabel("Predicted Probability (ASD)")
plt.title("Probability Distribution — ancestry corrected")
plt.legend(); plt.grid()
plt.savefig(os.path.join(output_dir, "prob_distribution.png"))
plt.close()

# 2) FP vs TP
fp_p = all_probs_arr[(all_preds_arr == 1) & (all_true_arr == 0)]
tp_p = all_probs_arr[(all_preds_arr == 1) & (all_true_arr == 1)]
plt.figure()
sns.kdeplot(fp_p, label="False Positives")
sns.kdeplot(tp_p, label="True Positives")
plt.legend(); plt.title("FP vs TP — ancestry corrected")
plt.savefig(os.path.join(output_dir, "fp_vs_tp.png"))
plt.close()

# 3) Confusion matrix
cm = confusion_matrix(all_true_arr, all_preds_arr)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Control", "ASD"],
            yticklabels=["Control", "ASD"])
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.title("Confusion Matrix — ancestry corrected")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
plt.close()

# 4) PR Curve
precision, recall, _ = precision_recall_curve(all_true_arr, all_probs_arr)
pr_auc = auc(recall, precision)
print(f"\nPR-AUC: {pr_auc:.3f}")
plt.figure()
plt.plot(recall, precision, label=f"PR-AUC = {pr_auc:.3f}")
plt.xlabel("Recall"); plt.ylabel("Precision")
plt.title("PR Curve — ancestry corrected")
plt.legend(); plt.grid()
plt.savefig(os.path.join(output_dir, "pr_curve.png"))
plt.close()

# 5) Permutation test
print("\n[INFO] Running permutation test...")
y_perm    = np.random.permutation(y)
aucs_perm = []
for train_idx, test_idx in skf.split(X_combined, y_perm):
    pipe.fit(X_combined[train_idx], y_perm[train_idx])
    probs = pipe.predict_proba(X_combined[test_idx])[:, 1]
    aucs_perm.append(roc_auc_score(y_perm[test_idx], probs))
print(f"Permuted-label AUC: {np.mean(aucs_perm):.3f}  (should be ~0.50)")

print("\n[DONE]")

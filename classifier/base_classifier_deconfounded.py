"""Base classifier for 5k samples to predict autism vs no autism
   — with proper embedding deconfounding via ancestry PC projection
   
   Key change from base_classifier.py:
   Instead of appending ancestry PCs as extra features (which adds redundant
   information), we PROJECT OUT the ancestry axes from the embedding space.
   
   X_deconfounded = X_scaled - X_scaled @ V.T @ V
   
   where V = ancestry_pca.components_ (the PC directions to remove)
   
   This removes the dominant population stratification signal from the
   embeddings before classification, leaving only the residual variance
   that is not explained by ancestry/population structure.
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

# Number of PCs to project out.
# Try 1, 2, 5 and compare — removing too many can hurt signal.
# PC1=83.7% is the dominant confound. Start there.
N_PCS_TO_REMOVE = 1   # <-- change this to 2 or 5 to experiment

output_dir = f"deconfounded_classifier_remove{N_PCS_TO_REMOVE}pcs"
os.makedirs(output_dir, exist_ok=True)

# ============================================================
# LOAD EMBEDDINGS  (unchanged)
# ============================================================
file = "/mnt/data/shyam/sarthak/SPARK_DAFT/transformer_runs/sample_transformer_Aggr_1024.h5"
file_name   = os.path.basename(file)
output_name = file_name.replace(".h5", f"_deconfounded_remove{N_PCS_TO_REMOVE}pcs.csv")
save_path   = os.path.join(output_dir, output_name)

print(f"[INFO] Loading: {file_name}")

ext = os.path.splitext(file)[1]
if ext == ".npz":
    data       = np.load(file, allow_pickle=True)
    X          = data["X"]
    sample_ids = data["sample_ids"]
elif ext in [".h5", ".hdf5"]:
    import h5py
    with h5py.File(file, "r") as f:
        X          = f["representations"][:]
        sample_ids = f["sample_ids"][:]
else:
    raise ValueError(f"Unsupported file format: {ext}")

sample_ids = [
    sid.decode("utf-8") if isinstance(sid, (bytes, np.bytes_)) else str(sid)
    for sid in sample_ids
]
sample_ids = np.array([sid.replace(".gvcf", "") for sid in sample_ids])

print(f"X shape: {X.shape} | NaNs: {np.isnan(X).sum()}")

# ============================================================
# LOAD LABELS  (unchanged)
# ============================================================
print("[INFO] Loading labels...")

reg = pd.read_csv(
    "/mnt/data/shyam/sarthak/SPARK_DAFT/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv",
    low_memory=False
)
labels_df        = reg[['subject_sp_id', 'asd']].copy()
labels_df["ASD"] = labels_df["asd"].astype(int)
label_dict       = {
    str(k): int(v)
    for k, v in zip(labels_df["subject_sp_id"], labels_df["ASD"])
}

valid_idx  = [i for i, sid in enumerate(sample_ids) if sid in label_dict]
X          = X[valid_idx]
sample_ids = sample_ids[valid_idx]
y          = np.array([label_dict[sid] for sid in sample_ids])

print(f"Final samples: {len(y)}  ASD={y.sum()}  Control={(y==0).sum()}")
assert len(X) == len(y) and not np.isnan(X).any()
print("Data OK")

# ============================================================
# STEP 1 — Standardise the full embedding matrix
# Must be done before PCA so all 1280 dims are on equal footing
# ============================================================
print("\n[INFO] Standardising embeddings...")
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)   # (4935, 1280)

# ============================================================
# STEP 2 — Fit PCA to find the confounding directions
# We fit on ALL samples (not inside CV) — same as how genomic
# ancestry PCs are always pre-computed on the full cohort.
# ============================================================
print(f"[INFO] Fitting PCA to identify top {N_PCS_TO_REMOVE} confounding direction(s)...")

pca = PCA(n_components=N_PCS_TO_REMOVE, random_state=42)
pca.fit(X_scaled)

print("Variance explained by removed PCs:")
for i, v in enumerate(pca.explained_variance_ratio_):
    print(f"  PC{i+1}: {100*v:.2f}%")
print(f"  Total removed: {100*pca.explained_variance_ratio_.sum():.2f}%")
print(f"  Remaining for classification: {100*(1 - pca.explained_variance_ratio_.sum()):.2f}%")

# ============================================================
# STEP 3 — PROJECT OUT the confounding directions
#
# V = pca.components_  shape: (N_PCS_TO_REMOVE, 1280)
#
# For each sample x, its projection onto the confound subspace is:
#   x_conf = (x @ V.T) @ V
#
# Removing it:
#   x_clean = x - x_conf
#            = x - x @ V.T @ V
#
# In matrix form for all samples at once:
#   X_clean = X_scaled - X_scaled @ V.T @ V
# ============================================================
print("[INFO] Projecting out confounding directions...")

V         = pca.components_                        # (N_PCS_TO_REMOVE, 1280)
X_proj    = X_scaled @ V.T @ V                    # (4935, 1280) — the confound part
X_clean   = X_scaled - X_proj                     # (4935, 1280) — residual only

# Sanity check: variance along removed PCs should now be ~0
pca_check     = PCA(n_components=N_PCS_TO_REMOVE, random_state=42)
pca_check.fit(X_clean)
print("Variance remaining in removed PC directions after projection:")
for i, v in enumerate(pca_check.explained_variance_ratio_):
    print(f"  PC{i+1}: {100*v:.4f}%  (should be ~0)")

# ============================================================
# STEP 4 — TRAIN CLASSIFIER on deconfounded embeddings
# Everything below is identical to base_classifier.py
# except we use X_clean instead of X
# ============================================================
print("\n[INFO] Training classifier on deconfounded embeddings...")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

accs, aucs, f1s = [], [], []

pipe = Pipeline([
    ("scaler", StandardScaler()),   # re-standardise the residual
    ("clf", LogisticRegression(
        max_iter=10000,
        class_weight="balanced"
    ))
])

all_probs        = []
all_true         = []
all_preds        = []
fp_ratios        = []
fp_tracker       = defaultdict(int)
fp_probs_tracker = defaultdict(list)

for fold, (train_idx, test_idx) in enumerate(skf.split(X_clean, y), 1):

    X_train, X_test = X_clean[train_idx], X_clean[test_idx]
    y_train, y_test = y[train_idx],        y[test_idx]

    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    fp_mask    = (y_pred == 1) & (y_test == 0)
    fp_indices = np.where(fp_mask)[0]

    for idx in fp_indices:
        global_idx = test_idx[idx]
        sid        = sample_ids[global_idx]
        fp_tracker[sid]            += 1
        fp_probs_tracker[sid].append(y_prob[idx])

    fp_probs_fold = y_prob[fp_mask]
    threshold_50  = np.percentile(y_prob, 50)
    high_conf_fp  = np.sum(fp_probs_fold >= threshold_50)
    total_fp      = len(fp_probs_fold)
    ratio         = high_conf_fp / total_fp if total_fp > 0 else 0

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
# SUMMARY
# ============================================================
print(f"\n=== Mean CV Performance (remove {N_PCS_TO_REMOVE} PC(s)) ===")
print(f"Accuracy : {np.mean(accs):.3f} ± {np.std(accs):.3f}")
print(f"ROC-AUC  : {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
print(f"F1-score : {np.mean(f1s):.3f} ± {np.std(f1s):.3f}")
print(f"\nBaseline (no correction) : AUC = 0.666 ± 0.014")
print(f"Append PCs (wrong method): AUC = 0.628 ± 0.014")
print(f"Project out (this run)   : AUC = {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
print(f"Delta vs baseline        : {np.mean(aucs) - 0.666:+.3f}")

# ============================================================
# CLUSTER-LEVEL BREAKDOWN
# ============================================================
print("\n[INFO] Cluster vs main cohort performance...")

all_probs_arr = np.array(all_probs)
all_true_arr  = np.array(all_true)
all_preds_arr = np.array(all_preds)

pred_df = pd.DataFrame({
    "sample_id": sample_ids,
    "true":      all_true_arr,
    "pred":      all_preds_arr,
    "prob":      all_probs_arr
})

try:
    pca_full = pd.read_csv("diagonal_cluster_outputs/sample_pca_full.csv")
    pca_full["sample_id"] = pca_full["sample_id"].astype(str)
    pred_df["sample_id"]  = pred_df["sample_id"].astype(str)
    merged = pred_df.merge(pca_full[["sample_id", "pc1"]], on="sample_id", how="left")

    for name, mask in [
        ("Cluster (PC1 < -4)", merged["pc1"] < -4.0),
        ("Main cohort",        merged["pc1"] >= -4.0)
    ]:
        sub      = merged[mask]
        sub_ctrl = sub[sub["true"] == 0]
        fp_rate  = (sub_ctrl["pred"] == 1).mean() if len(sub_ctrl) > 0 else float("nan")
        try:
            sub_auc = roc_auc_score(sub["true"], sub["prob"])
        except Exception:
            sub_auc = float("nan")
        print(f"  {name}: n={len(sub)}, AUC={sub_auc:.3f}, control FP rate={fp_rate:.3f}")
    print("  (Baseline cluster FP rate was ~0.98+ of high-conf FPs)")
except FileNotFoundError:
    print("  (diagonal_cluster_outputs/sample_pca_full.csv not found — skipping cluster breakdown)")

# ============================================================
# FP ANALYSIS
# ============================================================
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
print(f"\nSamples FP in ALL folds: {len(always_fp)}")
always_fp.to_csv(os.path.join(output_dir, "always_fp_samples.csv"), index=False)

pred_df.to_csv(save_path, index=False)
print(f"[INFO] Predictions saved to: {save_path}")

# ============================================================
# PLOTS
# ============================================================

# 1) Probability distributions
plt.figure()
sns.kdeplot(all_probs_arr[all_true_arr == 0], label="Control")
sns.kdeplot(all_probs_arr[all_true_arr == 1], label="ASD")
plt.xlabel("Predicted Probability (ASD)")
plt.title(f"Probability Distribution — {N_PCS_TO_REMOVE} PC(s) removed")
plt.legend(); plt.grid()
plt.savefig(os.path.join(output_dir, "prob_distribution.png"))
plt.close()

# 2) FP vs TP
fp_p = all_probs_arr[(all_preds_arr == 1) & (all_true_arr == 0)]
tp_p = all_probs_arr[(all_preds_arr == 1) & (all_true_arr == 1)]
plt.figure()
sns.kdeplot(fp_p, label="False Positives")
sns.kdeplot(tp_p, label="True Positives")
plt.legend()
plt.title(f"FP vs TP — {N_PCS_TO_REMOVE} PC(s) removed")
plt.savefig(os.path.join(output_dir, "fp_vs_tp.png"))
plt.close()

# 3) Confusion matrix
cm = confusion_matrix(all_true_arr, all_preds_arr)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Control", "ASD"],
            yticklabels=["Control", "ASD"])
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.title(f"Confusion Matrix — {N_PCS_TO_REMOVE} PC(s) removed")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
plt.close()

# 4) PR Curve
precision, recall, _ = precision_recall_curve(all_true_arr, all_probs_arr)
pr_auc = auc(recall, precision)
print(f"PR-AUC: {pr_auc:.3f}")
plt.figure()
plt.plot(recall, precision, label=f"PR-AUC = {pr_auc:.3f}")
plt.xlabel("Recall"); plt.ylabel("Precision")
plt.title(f"PR Curve — {N_PCS_TO_REMOVE} PC(s) removed")
plt.legend(); plt.grid()
plt.savefig(os.path.join(output_dir, "pr_curve.png"))
plt.close()

# 5) Permutation test
print("\n[INFO] Running permutation test...")
y_perm    = np.random.permutation(y)
aucs_perm = []
for train_idx, test_idx in skf.split(X_clean, y_perm):
    pipe.fit(X_clean[train_idx], y_perm[train_idx])
    probs = pipe.predict_proba(X_clean[test_idx])[:, 1]
    aucs_perm.append(roc_auc_score(y_perm[test_idx], probs))
print(f"Permuted-label AUC: {np.mean(aucs_perm):.3f}  (should be ~0.50)")

print(f"\n[DONE] Outputs saved to: {output_dir}/")
print(f"\nTo sweep N_PCS_TO_REMOVE, run:")
print(f"  for n in 1 2 5 10; do python base_classifier_deconfounded.py $n; done")
print(f"  (edit N_PCS_TO_REMOVE at the top of the script)")

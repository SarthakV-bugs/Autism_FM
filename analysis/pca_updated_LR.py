"""script removes PC1 contribution and retrains the classifier"""

import numpy as np
import pandas as pd
import os
import h5py
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

# =========================
# CONFIG
# =========================
embedding_file = "/mnt/data/shyam/sarthak/SPARK_DAFT/transformer_runs/sample_transformer_Aggr_1024.h5"
labels_file = "/mnt/data/shyam/sarthak/SPARK_DAFT/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv"

# Optional: saved predictions file
preds_file = "/mnt/data/shyam/sarthak/SPARK_DAFT/transformer_aggr_1024_plots/sample_transformer_Aggr_1024.csv"

output_dir = "pca_plots"
os.makedirs(output_dir, exist_ok=True)

# =========================
# LOAD EMBEDDINGS
# =========================
print("[INFO] Loading embeddings...")

with h5py.File(embedding_file, "r") as f:
    X = f["representations"][:]
    sample_ids = f["sample_ids"][:]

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

# Align
valid_idx = [i for i, sid in enumerate(sample_ids) if sid in label_dict]

X = X[valid_idx]
sample_ids = sample_ids[valid_idx]
y = np.array([label_dict[sid] for sid in sample_ids])

print("Final samples:", len(y))

# After loading embeddings
X_original = X.copy()

# =========================
# LOAD PREDICTIONS
# =========================
print("[INFO] Loading predictions...")

preds_df = pd.read_csv(preds_file)

# Ensure alignment
preds_df = preds_df.set_index("sample_id")
preds_df = preds_df.loc[sample_ids]

all_preds = preds_df["pred"].values
all_true = preds_df["true"].values

# False positive mask
fp_mask = (all_preds == 1) & (all_true == 0)

print("Total FP:", fp_mask.sum())

# =========================
# PCA
# =========================
print("[INFO] Running PCA...")

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

print("Explained variance:", pca.explained_variance_ratio_)


# =========================
# SAVE PCA OUTPUT (IMPORTANT)
# =========================
print("[INFO] Saving PCA outputs...")

pca_df = pd.DataFrame({
    "sample_id": sample_ids,
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1],
    "label": y,
    "pred": all_preds,
    "true": all_true,
    "is_fp": fp_mask.astype(int)
})

pca_df.to_csv(os.path.join(output_dir, "pca_embeddings.csv"), index=False)

# Optional: also save numpy version (faster reload)
np.save(os.path.join(output_dir, "X_pca.npy"), X_pca)

print("[INFO] PCA embeddings saved!")


# =========================
# QUICK DIAGONAL CHECK
# =========================
threshold = -4
diag_mask = X_pca[:, 0] < threshold

print("\n=== DIAGONAL CLUSTER CHECK ===")
print("Total in cluster:", diag_mask.sum())

print("Label distribution:")
print(pd.Series(y[diag_mask]).value_counts())

print("False positives in cluster:", fp_mask[diag_mask].sum())


# =========================
# PLOT 1: Scatter
# =========================
plt.figure(figsize=(8, 6))

plt.scatter(X_pca[y == 0, 0], X_pca[y == 0, 1],
            alpha=0.3, label="Control", s=10)

plt.scatter(X_pca[y == 1, 0], X_pca[y == 1, 1],
            alpha=0.3, label="ASD", s=10)

plt.scatter(X_pca[fp_mask, 0], X_pca[fp_mask, 1],
            color="red", label="False Positives", s=20)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA with False Positives Highlighted")
plt.legend()
plt.grid()

# plt.savefig(os.path.join(output_dir, "pca_fp_scatter.png"))
plt.close()

# =========================
# PLOT 2: Density + FP
# =========================
plt.figure(figsize=(8, 6))

sns.kdeplot(
    x=X_pca[y == 1, 0],
    y=X_pca[y == 1, 1],
    cmap="Reds",
    fill=True,
    alpha=0.4
)

sns.kdeplot(
    x=X_pca[y == 0, 0],
    y=X_pca[y == 0, 1],
    cmap="Blues",
    fill=True,
    alpha=0.4
)

plt.scatter(X_pca[fp_mask, 0], X_pca[fp_mask, 1],
            color="black", s=10, label="FP")

plt.title("PCA Density + False Positives")
plt.legend()

# plt.savefig(os.path.join(output_dir, "pca_density_fp.png"))
plt.close()

print("[INFO] PCA plots saved in:", output_dir)

# =========================
# REMOVE PC1 COMPONENT
# =========================
print("[INFO] Removing PC1 component...")

pc1_vector = pca.components_[0]   # (1280,)
pc1_projection = X @ pc1_vector   # (n_samples,)

# FULL removal
X_no_pc1 = X - np.outer(pc1_projection, pc1_vector)

# PARTIAL removal (optional experiment)
alpha = 0.5
X_partial = X - alpha * np.outer(pc1_projection, pc1_vector)

# COMBINED (MOST IMPORTANT)
X_combined = np.concatenate([
    X_no_pc1,
    X_pca[:, 0].reshape(-1, 1)
], axis=1)

print("Shapes:")
print("Original:", X.shape)
print("No PC1:", X_no_pc1.shape)
print("Combined:", X_combined.shape)


#quick classifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

print("[INFO] Training classifier on PC1-removed embeddings...")
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

def run_cv(X_data, y, name):
    print(f"\n[INFO] Training on: {name}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    aucs = []
    f1s = []
    accs = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_data, y)):
        X_train, X_val = X_data[train_idx], X_data[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = LogisticRegression(max_iter=1000, n_jobs=-1)
        model.fit(X_train, y_train)

        probs = model.predict_proba(X_val)[:, 1]

        # Default threshold = 0.5
        from sklearn.metrics import precision_recall_curve

        precision, recall, thresholds = precision_recall_curve(y_val, probs)

        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
        best_idx = np.argmax(f1_scores)

        best_thresh = thresholds[max(best_idx - 1, 0)]  # safe indexing
        preds = (probs >= best_thresh).astype(int)

        auc = roc_auc_score(y_val, probs)
        f1 = f1_score(y_val, preds)
        acc = accuracy_score(y_val, preds)

        print(f"{name} | Fold {fold+1} | AUC={auc:.4f} | F1={f1:.4f} | Acc={acc:.4f}")

        aucs.append(auc)
        f1s.append(f1)
        accs.append(acc)

    print(f"\n{name} | Mean AUC: {np.mean(aucs):.4f}")
    print(f"{name} | Mean F1: {np.mean(f1s):.4f}")
    print(f"{name} | Mean Acc: {np.mean(accs):.4f}")

    return np.mean(aucs), np.mean(f1s), np.mean(accs)
    
# =========================
# PCA-BASED LOW-DIM FEATURES
# =========================

# PC1 only
X_pc1 = X_pca[:, 0].reshape(-1, 1)

# PC1–PC5
X_pc5 = X_pca[:, :5]

# PC1–PC10 (optional but useful)
X_pc10 = X_pca[:, :10]

print("\n[INFO] PCA feature shapes:")
print("PC1:", X_pc1.shape)
print("PC5:", X_pc5.shape)
print("PC10:", X_pc10.shape)

# =========================
# RUN ALL EXPERIMENTS
# =========================
auc_o, f1_o, acc_o = run_cv(X_original, y, "Original")
auc_n, f1_n, acc_n = run_cv(X_no_pc1, y, "No_PC1")
auc_c, f1_c, acc_c = run_cv(X_combined, y, "Combined")

# NEW EXPERIMENTS
auc_p1, f1_p1, acc_p1 = run_cv(X_pc1, y, "PC1_only")
auc_p5, f1_p5, acc_p5 = run_cv(X_pc5, y, "PC1-5")
auc_p10, f1_p10, acc_p10 = run_cv(X_pc10, y, "PC1-10")

print("\n=== FINAL COMPARISON ===")
print(f"Original  | AUC={auc_o:.4f} | F1={f1_o:.4f} | Acc={acc_o:.4f}")
print(f"No_PC1    | AUC={auc_n:.4f} | F1={f1_n:.4f} | Acc={acc_n:.4f}")
print(f"Combined  | AUC={auc_c:.4f} | F1={f1_c:.4f} | Acc={acc_c:.4f}")

print(f"PC1_only  | AUC={auc_p1:.4f} | F1={f1_p1:.4f} | Acc={acc_p1:.4f}")
print(f"PC1-5     | AUC={auc_p5:.4f} | F1={f1_p5:.4f} | Acc={acc_p5:.4f}")
print(f"PC1-10    | AUC={auc_p10:.4f} | F1={f1_p10:.4f} | Acc={acc_p10:.4f}")

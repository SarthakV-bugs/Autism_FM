import numpy as np
import pandas as pd
import os
import h5py
import matplotlib.pyplot as plt
import seaborn as sns
import umap.umap_ as umap   # 🔥 NEW

# =========================
# CONFIG
# =========================
embedding_file = "/mnt/data/shyam/sarthak/SPARK_DAFT/transformer_runs/sample_transformer_Aggr_1024.h5"
labels_file = "/mnt/data/shyam/sarthak/SPARK_DAFT/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv"

preds_file = "/mnt/data/shyam/sarthak/SPARK_DAFT/transformer_aggr_1024_plots/sample_transformer_Aggr_1024.csv"

output_dir = "umap_plots"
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

# =========================
# LOAD PREDICTIONS
# =========================
print("[INFO] Loading predictions...")

preds_df = pd.read_csv(preds_file)

preds_df = preds_df.set_index("sample_id")
preds_df = preds_df.loc[sample_ids]

all_preds = preds_df["pred"].values
all_true = preds_df["true"].values

# False positive mask
fp_mask = (all_preds == 1) & (all_true == 0)

print("Total FP:", fp_mask.sum())

# =========================
# UMAP
# =========================
print("[INFO] Running UMAP...")

reducer = umap.UMAP(
    n_neighbors=30,
    min_dist=0.1,
    n_components=2,
    random_state=42
)

X_umap = reducer.fit_transform(X)

# =========================
# PLOT 1: Scatter
# =========================
plt.figure(figsize=(8, 6))

plt.scatter(X_umap[y == 0, 0], X_umap[y == 0, 1],
            alpha=0.3, label="Control", s=10)

plt.scatter(X_umap[y == 1, 0], X_umap[y == 1, 1],
            alpha=0.3, label="ASD", s=10)

plt.scatter(X_umap[fp_mask, 0], X_umap[fp_mask, 1],
            color="red", label="False Positives", s=20)

plt.xlabel("UMAP1")
plt.ylabel("UMAP2")
plt.title("UMAP with False Positives Highlighted")
plt.legend()
plt.grid()

plt.savefig(os.path.join(output_dir, "umap_fp_scatter.png"))
plt.close()

# =========================
# PLOT 2: Density + FP
# =========================
plt.figure(figsize=(8, 6))

sns.kdeplot(
    x=X_umap[y == 1, 0],
    y=X_umap[y == 1, 1],
    cmap="Reds",
    fill=True,
    alpha=0.4
)

sns.kdeplot(
    x=X_umap[y == 0, 0],
    y=X_umap[y == 0, 1],
    cmap="Blues",
    fill=True,
    alpha=0.4
)

plt.scatter(X_umap[fp_mask, 0], X_umap[fp_mask, 1],
            color="black", s=10, label="FP")

plt.title("UMAP Density + False Positives")
plt.legend()

plt.savefig(os.path.join(output_dir, "umap_density_fp.png"))
plt.close()

print("[INFO] UMAP plots saved in:", output_dir)
import h5py
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from tqdm import tqdm
from collections import defaultdict

# =========================
# CONFIG
# =========================
embedding_file = "/mnt/data/shyam/sarthak/SPARK_DAFT/embeddings_flank1024/embeddings_flank1024_subset5k_merged.h5"
labels_file = "/mnt/data/shyam/sarthak/SPARK_DAFT/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv"

MAX_VARIANTS = 500

# =========================
# LOAD LABELS
# =========================
print("[INFO] Loading labels...")
labels_df = pd.read_csv(labels_file, low_memory=False)

if "ASD" not in labels_df.columns:
    if "asd" in labels_df.columns:
        labels_df["ASD"] = labels_df["asd"].astype(int)
    else:
        raise ValueError("No ASD/asd column found")

label_dict = dict(zip(labels_df["subject_sp_id"], labels_df["ASD"]))

# =========================
# LOAD HDF5
# =========================
print("[INFO] Loading embeddings...")

with h5py.File(embedding_file, "r") as f:
    embeddings = f["embeddings"][:]      # (N_variants, 1280)
    sample_index = f["index"][:]         # maps each variant → sample id

print("Embeddings shape:", embeddings.shape)
print("Index shape:", sample_index.shape)

# =========================
# GROUP BY SAMPLE
# =========================
print("[INFO] Grouping variants by sample...")

sample_to_variants = defaultdict(list)

for i in tqdm(range(len(sample_index))):
    sid = sample_index[i]

    # decode if needed
    if isinstance(sid, (bytes, np.bytes_)):
        sid = sid.decode("utf-8")

    sid = str(sid).replace(".gvcf", "")

    if sid in label_dict:
        sample_to_variants[sid].append(i)

print("Total valid samples:", len(sample_to_variants))

# =========================
# ANALYSIS
# =========================
pc1_ratios = []
pc2_ratios = []
variant_counts = []
labels = []

print("[INFO] Running PCA per sample...")

for sid, indices in tqdm(sample_to_variants.items()):

    emb = embeddings[indices]  # (num_variants, 1280)

    if emb.shape[0] < 10:
        continue

    # subsample
    if emb.shape[0] > MAX_VARIANTS:
        idx = np.random.choice(emb.shape[0], MAX_VARIANTS, replace=False)
        emb = emb[idx]

    pca = PCA(n_components=3)
    pca.fit(emb)

    var_ratio = pca.explained_variance_ratio_

    pc1_ratios.append(var_ratio[0])
    pc2_ratios.append(var_ratio[1])
    variant_counts.append(emb.shape[0])
    labels.append(label_dict[sid])

pc1_ratios = np.array(pc1_ratios)
pc2_ratios = np.array(pc2_ratios)
variant_counts = np.array(variant_counts)
labels = np.array(labels)

print("\nProcessed samples:", len(pc1_ratios))

# =========================
# STATS
# =========================
print("\n=== GLOBAL STATS ===")
print("Mean PC1 variance:", pc1_ratios.mean())
print("Mean PC2 variance:", pc2_ratios.mean())

print("\nVariant count stats:")
print("Mean:", variant_counts.mean())
print("Std:", variant_counts.std())

# =========================
# ASD vs CONTROL
# =========================
asd_mask = labels == 1
ctrl_mask = labels == 0

print("\n=== ASD vs CONTROL ===")

print("PC1 variance:")
print("ASD:", pc1_ratios[asd_mask].mean())
print("Control:", pc1_ratios[ctrl_mask].mean())

print("\nPC2 variance:")
print("ASD:", pc2_ratios[asd_mask].mean())
print("Control:", pc2_ratios[ctrl_mask].mean())

# =========================
# SAVE
# =========================
df = pd.DataFrame({
    "pc1_var": pc1_ratios,
    "pc2_var": pc2_ratios,
    "num_variants": variant_counts,
    "label": labels
})

df.to_csv("variant_level_analysis_1024_5k.csv", index=False)

print("\n[INFO] Saved: variant_level_analysis.csv")

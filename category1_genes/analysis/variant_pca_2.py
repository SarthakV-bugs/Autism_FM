import h5py
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

# =========================
# CONFIG
# =========================
embedding_file = "/mnt/data/shyam/sarthak/SPARK_DAFT/embeddings_flank1024/variant_embeddings_flat_merged.h5"
labels_file = "/mnt/data/shyam/sarthak/SPARK_DAFT/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv"

MAX_VARIANTS = 500   # limit per sample (for speed)
DO_SIMILARITY = False

# =========================
# LOAD LABELS
# =========================
print("[INFO] Loading labels...")
labels_df = pd.read_csv(labels_file, low_memory=False)

# Extract correct columns (same as base classifier)
labels_df = labels_df[['subject_sp_id', 'asd']].copy()

# Convert to int
labels_df["ASD"] = labels_df["asd"].astype(int)

# Create mapping
label_dict = {
    str(k): int(v)
    for k, v in zip(labels_df["subject_sp_id"], labels_df["ASD"])
}
# =========================
# STORAGE
# =========================
pc1_ratios = []
pc2_ratios = []
variant_counts = []
labels = []
similarities = []

# =========================
# LOAD HDF5
# =========================
print("[INFO] Loading embeddings...")

with h5py.File(embedding_file, "r") as f:

    embeddings = f["embeddings"]                     # (N_variants, 1280)
    sample_ids = f["index/sample_ids"][:]            # (N_samples,)
    offsets = f["index/sample_offsets"][:]           # (N_samples + 1,)

    print("[INFO] Processing samples...")

    for i in tqdm(range(len(sample_ids))):

        # -------------------------
        # GET SAMPLE ID
        # -------------------------
        sid = sample_ids[i]

        # decode if bytes
        if isinstance(sid, bytes):
            sid = sid.decode()

        sid = str(sid)

        if sid not in label_dict:
            continue

        # -------------------------
        # GET VARIANTS FOR SAMPLE
        # -------------------------
        start = offsets[i]
        end = offsets[i + 1]

        emb = embeddings[start:end]   # (num_variants, 1280)

        if emb.shape[0] < 10:
            continue

        # -------------------------
        # SUBSAMPLE (for speed)
        # -------------------------
        if emb.shape[0] > MAX_VARIANTS:
            idx = np.random.choice(emb.shape[0], MAX_VARIANTS, replace=False)
            emb = emb[idx]

        # -------------------------
        # PCA
        # -------------------------
        pca = PCA(n_components=3)
        pca.fit(emb)

        var_ratio = pca.explained_variance_ratio_

        pc1_ratios.append(var_ratio[0])
        pc2_ratios.append(var_ratio[1])
        variant_counts.append(emb.shape[0])
        labels.append(label_dict[sid])

        # -------------------------
        # OPTIONAL SIMILARITY
        # -------------------------
        if DO_SIMILARITY:
            sim = cosine_similarity(emb)
            similarities.append(sim.mean())

# =========================
# CONVERT TO ARRAY
# =========================
pc1_ratios = np.array(pc1_ratios)
pc2_ratios = np.array(pc2_ratios)
variant_counts = np.array(variant_counts)
labels = np.array(labels)

# =========================
# SUMMARY STATS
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
# OPTIONAL SIMILARITY
# =========================
if DO_SIMILARITY:
    similarities = np.array(similarities)

    print("\n=== COSINE SIMILARITY ===")
    print("Mean similarity:", similarities.mean())

# =========================
# SAVE RESULTS
# =========================
df = pd.DataFrame({
    "pc1_var": pc1_ratios,
    "pc2_var": pc2_ratios,
    "num_variants": variant_counts,
    "label": labels
})

df.to_csv("variant_level_analysis.csv", index=False)

print("\n[INFO] Saved: variant_level_analysis.csv")
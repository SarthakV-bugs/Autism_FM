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
DO_SIMILARITY = False  # turn ON later if needed

# =========================
# LOAD LABELS
# =========================
print("[INFO] Loading labels...")
labels_df = pd.read_csv(labels_file)

label_dict = dict(zip(labels_df["subject_sp_id"], labels_df["ASD"]))

# =========================
# STORAGE
# =========================
pc1_ratios = []
pc2_ratios = []
variant_counts = []
labels = []

similarities = []  # optional

# =========================
# MAIN LOOP
# =========================
print("[INFO] Processing samples...")

with h5py.File(embedding_file, "r") as f:

    sample_ids = list(f.keys())  # assumes each key = sample

    for sid in tqdm(sample_ids):

        if sid not in label_dict:
            continue

        emb = f[sid][:]  # (num_variants, 1280)

        # Skip small samples
        if emb.shape[0] < 10:
            continue

        # Subsample for speed
        if emb.shape[0] > MAX_VARIANTS:
            idx = np.random.choice(emb.shape[0], MAX_VARIANTS, replace=False)
            emb = emb[idx]

        # =========================
        # PCA
        # =========================
        pca = PCA(n_components=3)
        pca.fit(emb)

        var_ratio = pca.explained_variance_ratio_

        pc1_ratios.append(var_ratio[0])
        pc2_ratios.append(var_ratio[1])
        variant_counts.append(emb.shape[0])
        labels.append(label_dict[sid])

        # =========================
        # Cosine similarity (optional)
        # =========================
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
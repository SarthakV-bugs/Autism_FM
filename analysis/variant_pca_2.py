import h5py
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from tqdm import tqdm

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

# Use SAME logic as base classifier
labels_df = labels_df[['subject_sp_id', 'asd']].copy()
labels_df["ASD"] = labels_df["asd"].astype(int)

label_dict = {
    str(k): int(v)
    for k, v in zip(labels_df["subject_sp_id"], labels_df["ASD"])
}

print("[INFO] Total labels:", len(label_dict))

# =========================
# STORAGE
# =========================
pc1_ratios = []
pc2_ratios = []
variant_counts = []
labels = []

# =========================
# LOAD HDF5
# =========================
print("[INFO] Loading embeddings...")

with h5py.File(embedding_file, "r") as f:

    embeddings = f["embeddings"]
    sample_ids = f["index/sample_ids"][:]
    offsets = f["index/sample_offsets"][:]

    # DEBUG
    print("\n[DEBUG] Example HDF5 sample_id:", sample_ids[0])
    print("[DEBUG] Example label key:", list(label_dict.keys())[0])

    print("[INFO] Processing samples...")

    valid_count = 0

    for i in tqdm(range(len(sample_ids))):

        # -------------------------
        # FIX SAMPLE ID (CRITICAL)
        # -------------------------
        sid = sample_ids[i]

        # bytes → string
        if isinstance(sid, bytes):
            sid = sid.decode()

        # 🔥 KEY FIX
        sid = str(sid).replace(".gvcf", "").strip()

        # -------------------------
        # MATCH LABEL
        # -------------------------
        if sid not in label_dict:
            continue

        valid_count += 1

        # -------------------------
        # GET VARIANTS
        # -------------------------
        start = offsets[i]
        end = offsets[i + 1]

        emb = embeddings[start:end]

        if emb.shape[0] < 10:
            continue

        # -------------------------
        # SUBSAMPLE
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

# =========================
# SANITY CHECK (IMPORTANT)
# =========================
print("\n[INFO] Valid samples used:", valid_count)

if valid_count == 0:
    raise ValueError("❌ No samples matched — ID mismatch still exists")

# =========================
# CONVERT TO ARRAY
# =========================
pc1_ratios = np.array(pc1_ratios)
pc2_ratios = np.array(pc2_ratios)
variant_counts = np.array(variant_counts)
labels = np.array(labels)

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

df.to_csv("variant_level_analysis.csv", index=False)

print("\n[INFO] Saved: variant_level_analysis.csv")

"""Prepare fixed-length genomic embedding tensors for transformer aggregation."""

import os
import pickle
import h5py
import numpy as np
import torch
from tqdm import tqdm

MAPPINGS_PATH = "/mnt/data/shyam/sarthak/SPARK_DAFT/miscellaneous/aligned_5k_mappings.pkl"
FLANK = "128"
MAX_LEN = 1200
EMBED_DIM = 1280
OUTPUT_PATH = "/mnt/data/shyam/sarthak/SPARK_DAFT/processed_embeddings_128.pt"


def chrom_to_int(chrom):
    if isinstance(chrom, bytes):
        chrom = chrom.decode("utf-8", errors="ignore")
    s = str(chrom).upper().replace("CHR", "").strip()

    if s.isdigit():
        return int(s)
    if s == "X":
        return 23
    if s == "Y":
        return 24
    if s in ("MT", "M"):
        return 25
    return 26


def fix_embedding_path(old_path):
    if "/embeddings/" in old_path:
        return old_path
    return old_path.replace("SPARK_DAFT/", "SPARK_DAFT/embeddings/")


with open(MAPPINGS_PATH, "rb") as f:
    data = pickle.load(f)

for flank in data["flank_files"]:
    data["flank_files"][flank] = fix_embedding_path(data["flank_files"][flank])

master_ids = data["master_ids"]
mappings = data["mappings"]
flank_files = data["flank_files"]
keys = data["dataset_keys"]

file_path = flank_files[FLANK]
print(f"Processing flank {FLANK} from: {file_path}")
print(f"MAX_LEN = {MAX_LEN}")

processed_data = []

with h5py.File(file_path, "r") as f:
    offsets = f[keys["offsets"]][:]
    embeddings = f[keys["embeddings"]]
    chromosomes = f[keys["chrom"]]
    positions = f[keys["pos"]]

    for sample_id in tqdm(master_ids, desc="Processing samples"):
        idx = mappings[FLANK][sample_id]

        start = int(offsets[idx])
        end = int(offsets[idx + 1])

        emb_slice = embeddings[start:end]
        chrom_slice = chromosomes[start:end]
        pos_slice = positions[start:end]

        num_vars = len(emb_slice)

        if num_vars > 0:
            order = sorted(
                range(num_vars),
                key=lambda j: (chrom_to_int(chrom_slice[j]), int(pos_slice[j]))
            )
            emb_sorted = np.asarray(emb_slice)[order]
        else:
            emb_sorted = np.zeros((0, EMBED_DIM), dtype=np.float32)

        if emb_sorted.ndim == 1:
            emb_sorted = emb_sorted.reshape(1, -1)

        emb_padded = np.zeros((MAX_LEN, EMBED_DIM), dtype=np.float32)
        mask = np.zeros(MAX_LEN, dtype=bool)

        keep = min(num_vars, MAX_LEN)
        if keep > 0:
            emb_padded[:keep] = emb_sorted[:keep]
            mask[:keep] = True

        processed_data.append({
            "embeddings": torch.from_numpy(emb_padded).float(),
            "mask": torch.from_numpy(mask),
            "sample_id": sample_id,
            "num_variants": num_vars,
        })

torch.save(processed_data, OUTPUT_PATH)
print(f"Saved {len(processed_data)} samples to: {OUTPUT_PATH}")
print(f"Shape per sample: [{MAX_LEN}, {EMBED_DIM}]")

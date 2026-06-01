#!/usr/bin/env python

"""
Prepare fixed-length per-sample tensors with gene IDs from merged flank1024 HDF5.

Output (CONFIG["processed_pt"]):
{
  "samples": [
     {
       "embeddings": float32 [MAX_LEN, EMBED_DIM],
       "mask": bool [MAX_LEN],
       "gene_ids": int64 [MAX_LEN] (-1 = padding),
       "sample_id": "SP0003142",
       "num_variants": int,
     },
     ...
  ],
  "gene_vocab": {gene_string: index},
  "meta": {"max_len": int, "embed_dim": int},
}
"""

import h5py
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
from config import CONFIG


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


def main():
    cfg = CONFIG
    h5_path = Path(cfg["h5_file"])
    assert h5_path.exists(), h5_path

    max_len = cfg["max_len"]
    embed_dim = cfg["embed_dim"]

    print(f"[INFO] Opening H5: {h5_path}")
    with h5py.File(h5_path, "r") as f:
        emb_ds = f["embeddings"]            # (N_var, 1280)
        genes_ds = f["genes"]               # (N_var,)
        chr_ds = f["chromosomes"]           # (N_var,)
        pos_ds = f["positions"]             # (N_var,)
        idx_grp = f["index"]
        sample_ids = idx_grp["sample_ids"]  # (N_samples,)
        offsets = idx_grp["sample_offsets"] # (N_samples+1,)

        n_samples = sample_ids.shape[0]
        n_vars = emb_ds.shape[0]
        print(f"[INFO] N_samples={n_samples}, N_variants={n_vars}")

        # global gene vocab
        gene_strings = np.array([g.decode("utf-8") for g in genes_ds])
        unique_genes = np.unique(gene_strings)
        gene_vocab = {g: i for i, g in enumerate(unique_genes)}
        print(f"[INFO] gene_vocab size = {len(gene_vocab)}")

        samples = []

        for i in tqdm(range(n_samples), desc="Building samples"):
            sid_full = sample_ids[i].decode("utf-8")      # 'SP0003142.gvcf'
            sid = sid_full.replace(".gvcf", "")           # 'SP0003142'

            start = int(offsets[i])
            end = int(offsets[i + 1])

            emb_slice = emb_ds[start:end]
            gene_slice = gene_strings[start:end]
            chr_slice = chr_ds[start:end]
            pos_slice = pos_ds[start:end]

            num_vars = len(emb_slice)

            if num_vars > 0:
                order = sorted(
                    range(num_vars),
                    key=lambda j: (chrom_to_int(chr_slice[j]), int(pos_slice[j])),
                )
                emb_sorted = np.asarray(emb_slice)[order]
                genes_sorted = np.asarray(gene_slice)[order]
            else:
                emb_sorted = np.zeros((0, embed_dim), dtype=np.float32)
                genes_sorted = np.zeros((0,), dtype=object)

            emb_padded = np.zeros((max_len, embed_dim), dtype=np.float32)
            mask = np.zeros(max_len, dtype=bool)
            gene_ids = -np.ones(max_len, dtype=np.int64)

            keep = min(num_vars, max_len)
            if keep > 0:
                emb_padded[:keep] = emb_sorted[:keep]
                mask[:keep] = True
                gene_ids[:keep] = [gene_vocab[g] for g in genes_sorted[:keep]]

            samples.append(
                {
                    "embeddings": torch.from_numpy(emb_padded).float(),
                    "mask": torch.from_numpy(mask),
                    "gene_ids": torch.from_numpy(gene_ids),
                    "sample_id": sid,
                    "num_variants": num_vars,
                }
            )

    out = {"samples": samples, "gene_vocab": gene_vocab, "meta": {"max_len": max_len, "embed_dim": embed_dim}}
    out_path = Path(cfg["processed_pt"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, out_path)
    print(f"[INFO] Saved {len(samples)} samples -> {out_path}")
    print(f"[INFO] Per-sample shape: [{max_len}, {embed_dim}]  gene_vocab={len(gene_vocab)}")


if __name__ == "__main__":
    main()
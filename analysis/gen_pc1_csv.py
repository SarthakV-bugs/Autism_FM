"""
gen_pc1_csv.py — Generate pc1_coords.csv from the H5 embeddings file.

ROOT CAUSE of "1 bin" warning:
  --pc1_csv was pointed at the *predictions* CSV which has a prob_asd column
  (values ≈ 0/1, near-binary).  pd.qcut on near-binary data collapses to
  1 bin, so no ancestry stratification happened at all.

This script reads the raw *representations* (shape: N×1280) from your H5
file, runs PCA, and saves a proper pc1_coords.csv with continuous PC1 scores.

Usage:
    python gen_pc1_csv.py \
        --h5    /path/to/sample_hier_Aggr_256_5k.h5 \
        --out   /path/to/pc1_coords.csv \
        --n_pcs 10          # saves PC1–PC10, default 10
"""

import argparse
import h5py
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5",    required=True,
                        help="Path to the H5 embeddings file "
                             "(must contain 'representations' and 'sample_ids')")
    parser.add_argument("--out",   required=True,
                        help="Output CSV path, e.g. pc1_coords.csv")
    parser.add_argument("--n_pcs", type=int, default=10,
                        help="Number of PCs to save (default 10)")
    args = parser.parse_args()

    print(f"[gen_pc1] Loading {args.h5} ...")
    with h5py.File(args.h5, "r") as f:
        X          = f["representations"][:]           # (N, D)
        sample_ids = f["sample_ids"][:]

    sample_ids = [
        sid.decode("utf-8") if isinstance(sid, (bytes, np.bytes_)) else str(sid)
        for sid in sample_ids
    ]
    sample_ids = [sid.replace(".gvcf", "") for sid in sample_ids]

    print(f"[gen_pc1] Representations shape: {X.shape}")
    print(f"[gen_pc1] NaN count: {np.isnan(X).sum()}")

    # Standardise before PCA
    X_scaled = StandardScaler().fit_transform(X)

    # PCA
    n_pcs = min(args.n_pcs, X.shape[1], X.shape[0])
    print(f"[gen_pc1] Running PCA (n_components={n_pcs}) ...")
    pca      = PCA(n_components=n_pcs, random_state=42)
    coords   = pca.fit_transform(X_scaled)       # (N, n_pcs)

    explained = pca.explained_variance_ratio_ * 100
    print("[gen_pc1] Explained variance per PC:")
    for i, ev in enumerate(explained):
        print(f"  PC{i+1}: {ev:.2f}%")

    # Build output DataFrame
    cols = ["sample_id"] + [f"PC{i+1}" for i in range(n_pcs)]
    df   = pd.DataFrame(
        np.column_stack([sample_ids, coords]),
        columns=cols
    )
    for c in cols[1:]:
        df[c] = df[c].astype(float)

    df.to_csv(args.out, index=False)
    print(f"[gen_pc1] Saved {len(df)} rows → {args.out}")
    print(f"[gen_pc1] PC1 stats: mean={df['PC1'].mean():.3f}  "
          f"std={df['PC1'].std():.3f}  "
          f"min={df['PC1'].min():.3f}  "
          f"max={df['PC1'].max():.3f}")

if __name__ == "__main__":
    main()

import h5py
import numpy as np
import torch
from collections import Counter
import pickle
from pathlib import Path


def clean_id(raw_id):
    if isinstance(raw_id, bytes):
        s = raw_id.decode('utf-8', errors='ignore')
    else:
        s = str(raw_id)
    return s.split('.')[0].strip().upper()


# ========================= CONFIG =========================
flank_files = {
    '128': '/path/to/128_flank_5k.h5',
    '256': '/path/to/256_flank_5k.h5',
    '512': '/path/to/512_flank_5k.h5',
    '1024': '/path/to/1024_flank_5k.h5'
}

# Common dataset keys — CHANGE THESE to match your .h5 files
DATASET_KEYS = {
    'sample_ids': 'sample_ids',  # or 'ids', 'sample_id'
    'embeddings': 'embeddings',  # e.g. 'embeddings_1024' if named differently per file
    'chrom': 'chrom',
    'pos': 'pos',  # or 'start', 'position'
    # 'num_variants': 'num_variants' # if present
}

master_output = 'aligned_5k_data.pkl'  # will save mappings + master list
# =========================================================

mappings = {}
all_clean_ids = None

print("=== Running Alignment Precheck ===")
for flank_name, fpath in flank_files.items():
    with h5py.File(fpath, 'r') as f:
        raw_ids = f[DATASET_KEYS['sample_ids']][:]
        clean_ids = [clean_id(x) for x in raw_ids]

        print(f"\n{flank_name} flank → {len(clean_ids)} samples")
        dups = [k for k, v in Counter(clean_ids).items() if v > 1]
        if dups:
            print(f"  WARNING: Duplicates found: {dups}")

        mappings[flank_name] = {cid: idx for idx, cid in enumerate(clean_ids)}

        if all_clean_ids is None:
            all_clean_ids = set(clean_ids)
        else:
            all_clean_ids &= set(clean_ids)

master_ids = sorted(list(all_clean_ids))  # reproducible order
print(f"\n✅ Final aligned samples: {len(master_ids)} (should be 5000)")

if len(master_ids) != 5000:
    print("⚠️  Not all samples match across files! Fix IDs before continuing.")

# Save mappings for reuse
with open(master_output, 'wb') as f:
    pickle.dump({
        'master_ids': master_ids,
        'mappings': mappings,
        'flank_files': flank_files,
        'dataset_keys': DATASET_KEYS
    }, f)

print(f"✅ Mappings saved to {master_output}")
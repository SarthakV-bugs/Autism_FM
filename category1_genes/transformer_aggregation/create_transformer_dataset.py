import h5py
import numpy as np
import torch
import pickle
from tqdm import tqdm

# ========================= CONFIG =========================
MAPPINGS_PATH = '/mnt/data/shyam/sarthak/SPARK_DAFT/aligned_5k_mappings.pkl'
FLANK = '1024'
MAX_LEN = 1200  # ← Safe, above your max of 953
OUTPUT_PATH = f'/mnt/data/shyam/sarthak/SPARK_DAFT/transformer_ready_{FLANK}.pt'


def chrom_to_int(chrom):
    if isinstance(chrom, bytes):
        chrom = chrom.decode('utf-8', errors='ignore')
    s = str(chrom).upper().replace('CHR', '').strip()
    if s.isdigit():
        return int(s)
    elif s == 'X':
        return 23
    elif s == 'Y':
        return 24
    elif s in ('MT', 'M'):
        return 25
    else:
        return 26


# Load mappings
with open(MAPPINGS_PATH, 'rb') as f:
    data = pickle.load(f)

master_ids = data['master_ids']
mappings = data['mappings']
flank_files = data['flank_files']
keys = data['dataset_keys']

file_path = flank_files[FLANK]
print(f"Processing {FLANK} flank from: {file_path}")
print(f"MAX_LEN = {MAX_LEN}  (max variants in data = 953)")

processed_data = []
truncated_count = 0

with h5py.File(file_path, 'r') as f:
    offsets = f[keys['offsets']][:]
    embeddings = f[keys['embeddings']]  # (total_variants, 1280)
    chromosomes = f[keys['chrom']]
    positions = f[keys['pos']]

    for sample_id in tqdm(master_ids, desc="Processing samples"):
        idx = mappings[FLANK][sample_id]

        start = offsets[idx]
        end = offsets[idx + 1]

        emb_slice = embeddings[start:end]
        chrom_slice = chromosomes[start:end]
        pos_slice = positions[start:end]

        num_vars = len(emb_slice)

        # Genomic sort: (chrom, position)
        chrom_ints = np.array([chrom_to_int(chrom_slice[j]) for j in range(num_vars)], dtype=np.int64)
        pos_ints = np.array([int(pos_slice[j]) for j in range(num_vars)], dtype=np.int64)
        sort_idx = np.lexsort((pos_ints, chrom_ints))  # lexsort: last key is primary

        emb_sorted = emb_slice[sort_idx]

        # Safe padding - NO unnecessary truncation
        if num_vars > MAX_LEN:
            emb_padded = emb_sorted[:MAX_LEN].copy()
            mask = np.ones(MAX_LEN, dtype=bool)
            truncated_count += 1
        else:
            emb_padded = np.zeros((MAX_LEN, 1280), dtype=np.float32)
            emb_padded[:num_vars] = emb_sorted
            mask = np.concatenate([np.ones(num_vars, dtype=bool),
                                   np.zeros(MAX_LEN - num_vars, dtype=bool)])

        processed_data.append({
            'embeddings': torch.from_numpy(emb_padded).float(),
            'mask': torch.from_numpy(mask),
            'sample_id': sample_id,
            'num_variants': num_vars
        })

torch.save(processed_data, OUTPUT_PATH)
print(f"\n✅ Processing completed!")
print(f"   Saved {len(processed_data)} samples")
print(f"   Truncated samples: {truncated_count} (should be 0)")
print(f"   Final file: {OUTPUT_PATH}")
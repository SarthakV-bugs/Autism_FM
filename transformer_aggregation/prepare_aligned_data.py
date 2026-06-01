"""script to prepare data as an input for transformer aggregation"""

import h5py
import numpy as np
import torch
import pickle
from tqdm import tqdm

# ========================= CONFIG =========================
MAPPINGS_PATH = '/mnt/data/shyam/sarthak/SPARK_DAFT/miscellaneous/aligned_5k_mappings.pkl'
FLANK = '128' #update the flank size to prepare the input data for transformer
MAX_LEN = 1200
OUTPUT_PATH = '/mnt/data/shyam/sarthak/SPARK_DAFT/processed_dataset_128.pt'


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
    
# Correct the base directory since you moved folders to /embeddings/
for flank in data['flank_files']:
    old_path = data['flank_files'][flank]
    # This inserts '/embeddings/' into the path string
    data['flank_files'][flank] = old_path.replace('SPARK_DAFT/', 'SPARK_DAFT/embeddings/')

master_ids = data['master_ids']
mappings = data['mappings']
flank_files = data['flank_files']
keys = data['dataset_keys']

file_path = flank_files[FLANK]
print(f"Processing {FLANK} flank from: {file_path}")
print(f"MAX_LEN = {MAX_LEN}")

processed_data = []

with h5py.File(file_path, 'r') as f:
    offsets = f[keys['offsets']][:]
    embeddings = f[keys['embeddings']]
    chromosomes = f[keys['chrom']]
    positions = f[keys['pos']]

    for sample_id in tqdm(master_ids, desc="Processing samples"):
        idx = mappings[FLANK][sample_id]

        start = int(offsets[idx])
        end = int(offsets[idx + 1])

        # Force 2D slice
        emb_slice = embeddings[start:end]  # should be [N, 1280]
        chrom_slice = chromosomes[start:end]
        pos_slice = positions[start:end]

        num_vars = len(emb_slice)

        # === GENOMIC SORT ===
        sort_keys = [(chrom_to_int(chrom_slice[j]), int(pos_slice[j])) for j in range(num_vars)]
        sort_idx = np.argsort(sort_keys)

        emb_sorted = emb_slice[sort_idx]  # ensure 2D

        # Make absolutely sure it's 2D
        if emb_sorted.ndim != 2:
            emb_sorted = emb_sorted.reshape(-1, emb_sorted.shape[-1])

        # === Padding ===
        if num_vars > MAX_LEN:
            emb_padded = emb_sorted[:MAX_LEN].copy()
            mask = np.ones(MAX_LEN, dtype=bool)
        else:
            pad_len = MAX_LEN - num_vars
            # Safer padding
            emb_padded = np.zeros((MAX_LEN, emb_sorted.shape[1]), dtype=np.float32)
            emb_padded[:num_vars] = emb_sorted
            mask = np.concatenate([np.ones(num_vars, dtype=bool), np.zeros(pad_len, dtype=bool)])

        processed_data.append({
            'embeddings': torch.from_numpy(emb_padded).float(),  # [MAX_LEN, 1280]
            'mask': torch.from_numpy(mask),  # [MAX_LEN]
            'sample_id': sample_id,
            'num_variants': num_vars
        })

torch.save(processed_data, OUTPUT_PATH)
print(f"\n Successfully saved {len(processed_data)} samples to:")
print(OUTPUT_PATH)
print(f"   Shape per sample: [{MAX_LEN}, 1280]")

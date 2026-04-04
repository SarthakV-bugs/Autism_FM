"""
Merge 4 shard HDF5 files into one final file.
Copies all embeddings + metadata and rebuilds global sample_offsets index.
"""

import h5py
import numpy as np
from tqdm import tqdm

input_files = [
    'variant_embeddings_flat.part0.h5',
    'variant_embeddings_flat.part1.h5',
    'variant_embeddings_flat.part2.h5',
    'variant_embeddings_flat.part3.h5'
]
output_file = 'variant_embeddings_flat_merged.h5'

#check to verify correct order of the shards in the input files before merging
for f in input_files:
    with h5py.File(f, 'r') as hf:
        print(f, hf.attrs["shard_id"])

print("[INFO] Starting merge process...")

# First pass: collect metadata
all_sample_ids = []
all_offsets = [0]
total_variants = 0

print("[INFO] Collecting metadata from shards...")
for fpath in input_files:
    with h5py.File(fpath, 'r') as f:
        sample_ids = f['index/sample_ids'].asstr()[()]
        num_variants = f['index/num_variants'][()]

        all_sample_ids.extend(sample_ids)
        for nv in num_variants:
            total_variants += nv
            all_offsets.append(total_variants)

print(f"[INFO] Total: {len(all_sample_ids):,} samples, {total_variants:,} variants")

# Create output file
print(f"[INFO] Creating merged file: {output_file}")
with h5py.File(output_file, 'w') as out:
    # Create datasets
    str_dt = h5py.string_dtype(encoding='utf-8')

    emb_ds = out.create_dataset('embeddings', (total_variants, 1280), dtype=np.float32)
    vid_ds = out.create_dataset('variant_ids', (total_variants,), dtype=str_dt)
    gene_ds = out.create_dataset('genes', (total_variants,), dtype=str_dt)
    chrom_ds = out.create_dataset('chromosomes', (total_variants,), dtype=str_dt)
    pos_ds = out.create_dataset('positions', (total_variants,), dtype=np.int64)

    # Copy data from shards
    print("[INFO] Copying data from shards...")
    row = 0
    for fpath in tqdm(input_files, desc="Merging shards"):
        with h5py.File(fpath, 'r') as f:
            n = f['embeddings'].shape[0]

            emb_ds[row:row + n] = f['embeddings'][()]
            vid_ds[row:row + n] = f['variant_ids'].asstr()[()]
            gene_ds[row:row + n] = f['genes'].asstr()[()]
            chrom_ds[row:row + n] = f['chromosomes'].asstr()[()]
            pos_ds[row:row + n] = f['positions'][()]

            row += n

    # Write index
    print("[INFO] Writing index...")
    index_group = out.create_group('index')
    # index_group.create_dataset('sample_ids', data=np.asarray(all_sample_ids, dtype=object), dtype=str_dt)
    index_group.create_dataset('sample_ids', data=np.array(all_sample_ids, dtype=str_dt))
    index_group.create_dataset('sample_offsets', data=np.asarray(all_offsets, dtype=np.int64))
    index_group.create_dataset('num_variants', data=np.diff(all_offsets).astype(np.int32))

    # Write attributes
    out.attrs['model'] = 'NT-500M-Human-Ref'
    out.attrs['embedding_dim'] = 1280
    out.attrs['total_samples'] = len(all_sample_ids)
    out.attrs['total_variants'] = total_variants
    out.attrs['merged_from_shards'] = 4

print(f"\n SUCCESS!")
print(f"Merged file: {output_file}")
print(f"Total samples: {len(all_sample_ids):,}")
print(f"Total variants: {total_variants:,}")

"""script to aggregate the variant level embeddings into sample embeddings by taking the mean across the rows"""

import h5py
import numpy as np

file = ""
out_file = ""

with h5py.File(file, 'r') as hf:
    embeddings = hf['embeddings']
    offsets = hf['index/sample_offsets'][:]
    sample_ids = hf['index/sample_ids'][:]

    num_samples = len(offsets) - 1
    emb_dim = embeddings.shape[1]

    X = np.zeros((num_samples, emb_dim), dtype=np.float32)

    for i in range(num_samples):
        start = offsets[i]
        end = offsets[i+1]

        X[i] = embeddings[start:end].mean(axis=0)

print("Sample level embeddings shape:", X.shape)

#save the sample level representations

np.savez_compressed(
    out_file,
    X=X,
    sample_ids=sample_ids
)

print(f"Saved to {out_file}")
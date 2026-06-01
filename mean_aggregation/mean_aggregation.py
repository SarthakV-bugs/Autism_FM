"""script to aggregate the variant level embeddings into sample embeddings by taking the mean across the rows"""

import h5py
import numpy as np

file = "embeddings_flank128_subset5k_merged.h5"
out_file = "sample_embeddings_flank128_5k.npz"

with h5py.File(file, 'r') as hf:
    embeddings = hf['embeddings']
    offsets = hf['index/sample_offsets'][:]
    sample_ids = hf['index/sample_ids'][:]

    num_samples = len(offsets) - 1
    emb_dim = embeddings.shape[1]

    # X = np.zeros((num_samples, emb_dim), dtype=np.float32)
    #change for 128, 1024
    X = np.full((num_samples, emb_dim), np.nan, dtype=np.float32)

    #updated to check for zero variants or empty arrays
    empty_count = 0
    print("NaNs in raw embeddings:", np.isnan(embeddings[:]).sum())

    for i in range(num_samples):
        start = offsets[i]
        end = offsets[i+1]

        # if end > start:
        #
        #     X[i] = embeddings[start:end].mean(axis=0)
        # else:
        #     #handle empty samples
        #     X[i] = np.nan
        #     empty_count += 1
        slice_emb = embeddings[start:end]

        if slice_emb.shape[0] > 0:
            X[i] = np.nanmean(slice_emb, axis=0)
        else:
            empty_count += 1
        
print("Sample with zero variants:", empty_count )
print("Total NaNs in X:", np.isnan(X).sum())
print("Samples with NaN:", np.isnan(X).any(axis=1).sum())
print("Sample level embeddings shape:", X.shape)

#save the sample level representations

np.savez_compressed(
    out_file,
    X=X,
    sample_ids=sample_ids
)

print(f"Saved to {out_file}")



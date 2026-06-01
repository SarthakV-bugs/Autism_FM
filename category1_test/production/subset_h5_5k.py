"""script to extract 5k samples or more from the merged embeddings in .h5 format"""
import h5py
import numpy as np

##CONFIG
INPUT_H5 = "/mnt/data/shyam/sarthak/SPARK_DAFT/embeddings_flank1024/variant_embeddings_flat_merged.h5"
OUTPUT_H5 = "/mnt/data/shyam/sarthak/SPARK_DAFT/embeddings_flank1024/embeddings_flank1024_subset5k_merged.h5"
SUBSET_FILE = "../subset_5000_samples.txt" #list of sample ids to be filtered from the original 16k

##load the subset list
with open(SUBSET_FILE) as f:
    keep_samples = set([line.strip() for line in f]) #samples to be kept

print(f"[INFO] Loaded {len(keep_samples)} target samples")

##Load HDF5
with h5py.File(INPUT_H5, mode="r") as f:

    embeddings = f["embeddings"]
    variant_ids = f["variant_ids"]
    chromosomes = f["chromosomes"]
    positions = f["positions"]
    genes = f["genes"]

    sample_ids = f["index/sample_ids"][:]
    offsets = f["index/sample_offsets"][:]

    #decode sample_ids
    sample_ids = sample_ids.astype(str)

    print(f"[INFO] Total samples in file: {len(sample_ids)}")

    #filter using the subset list
    keep_indices = [i for i, sid in enumerate(sample_ids) if sid in keep_samples]

    print(f"[INFO] Keeping {len(keep_indices)} samples")

    if len(keep_indices) != 5000:
        print("[WARNING] Expected 5000 samples - MISMATCH")


    #Extract data
    new_embeddings = []
    new_variant_ids = []
    new_chromosomes = []
    new_positions = []
    new_genes = []

    new_offsets = [0]
    new_sample_ids = []

    for i in keep_indices:
        start = offsets[i]
        end = offsets[i + 1]

        new_embeddings.append(embeddings[start:end])
        new_variant_ids.append(variant_ids[start:end])
        new_chromosomes.append(chromosomes[start:end])
        new_positions.append(positions[start:end])
        new_genes.append(genes[start:end])

        new_offsets.append(new_offsets[-1] + (end - start))
        new_sample_ids.append(sample_ids[i])


    print("[INFO] Concatenating arrays...")

    new_embeddings = np.vstack(new_embeddings)
    new_variant_ids = np.concatenate(new_variant_ids)
    new_chromosomes = np.concatenate(new_chromosomes)
    new_positions = np.concatenate(new_positions)
    new_genes = np.concatenate(new_genes)

    assert new_offsets[-1] == len(new_embeddings), "OFFSET MISMATCH!"

    new_offsets = np.array(new_offsets)
    new_sample_ids = np.array(new_sample_ids, dtype="S")

##new HDF5
with h5py.File(OUTPUT_H5, "w") as f:
    f.create_dataset("embeddings", data=new_embeddings)
    f.create_dataset("variant_ids", data=new_variant_ids)
    f.create_dataset("chromosomes", data=new_chromosomes)
    f.create_dataset("positions", data=new_positions)
    f.create_dataset("genes", data=new_genes)

    grp = f.create_group("index")
    grp.create_dataset("sample_ids", data=new_sample_ids)
    grp.create_dataset("sample_offsets", data=new_offsets)
    grp.create_dataset("num_variants", data=[len(new_embeddings)])

print("[SUCCESS] Saved subset HDF5")

##Final check
unique_samples = set([sid.decode() for sid in new_sample_ids])
print("[CHECK] Unique samples:", len(unique_samples))
print("[CHECK] Total variants:", len(new_embeddings))




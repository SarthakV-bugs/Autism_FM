"""filters 5k samples from the tokenized dataset using the subset list"""

from datasets import load_from_disk

# load dataset
ds = load_from_disk("dataset_tokenized_flank512")

# load saved sample list
with open("subset_5000_samples.txt") as f:
    subset_samples = [line.strip() for line in f]

subset_set = set(subset_samples)

print("Total subset samples:", len(subset_set))

# filter dataset
ds_subset = ds.filter(
    lambda x: x["sample_id"] in subset_set,
    num_proc=16
)

# save subset dataset
ds_subset.save_to_disk("/mnt/data/shyam/sarthak/SPARK_DAFT/dataset_tokenized_flank512_subset5000")

print("Subset dataset saved.")

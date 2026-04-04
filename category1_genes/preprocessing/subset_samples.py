from datasets import load_from_disk
import random

"""Script to subset samples from the tokenized dataset 
and using the saved list to subset later from 128 flank 16k samples"""

# load dataset
ds = load_from_disk("dataset_tokenized_flank256")

# get unique sample ids
sample_ids = list(set(ds["sample_id"]))

print("Total samples:", len(sample_ids))

# sample 5000
random.seed(42)
subset_samples = random.sample(sample_ids, 5000)

# save subset ids
with open("subset_5000_samples.txt", "w") as f:
    for s in subset_samples:
        f.write(f"{s}\n")

# convert to set for faster filtering
subset_set = set(subset_samples)

# filter dataset
ds_subset = ds.filter(
    lambda x: x["sample_id"] in subset_set,
    num_proc=16
)

# save subset dataset
ds_subset.save_to_disk("/mnt/data/shyam/sarthak/SPARK_DAFT/dataset_tokenized_5k/dataset_tokenized_flank256_subset5000")

print("Subset dataset saved.")

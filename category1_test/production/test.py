from datasets import load_from_disk
from tqdm import tqdm

ds = load_from_disk("/mnt/data/shyam/sarthak/SPARK_DAFT/dataset_tokenized")

seen = set()
prev = None
for rec in tqdm(ds, desc="Checking", total=min(50000, len(ds))):
    sid = rec.get("sample_id")
    if sid != prev and prev is not None:
        if sid in seen:
            print("❌ NOT GROUPED - need --sort_by_sample")
            break
        seen.add(prev)
    prev = sid
else:
    print("✅ GROUPED - skip --sort_by_sample")


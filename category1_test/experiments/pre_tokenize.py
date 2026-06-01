"""
Preprocessing script - tokenizes sequences while PRESERVING metadata
"""

import os
from datasets import load_from_disk
from transformers import AutoTokenizer

os.environ["HF_HOME"] = "/mnt/data/shyam/sarthak/hf_cache/huggingface"

print("Loading dataset...")
dataset = load_from_disk("/mnt/data/shyam/sarthak/SPARK_DAFT/processed_dataset")

print(f"Original columns: {dataset.column_names}")
print(f"Total sequences: {len(dataset):,}")

print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    "InstaDeepAI/nucleotide-transformer-500m-human-ref",
    trust_remote_code=True
)

def tokenize_with_metadata(batch):
    """
    Tokenize sequences while preserving ALL metadata columns
    """
    # Tokenize the sequences
    tokenized = tokenizer(
        batch["sequences"],
        truncation=True,
        max_length=2048,
        padding=False,
        return_special_tokens_mask=True
    )

    # CRITICAL: Return tokenized data + all original metadata
    # This preserves sample_id, variant_id, gene, chromosome, position, etc.
    result = {
        'input_ids': tokenized['input_ids'],
        'attention_mask': tokenized['attention_mask'],
        'special_tokens_mask': tokenized['special_tokens_mask']
    }

    # Preserve all other columns from original dataset
    for key in batch.keys():
        if key != 'sequences':  # Don't keep raw sequences
            result[key] = batch[key]

    return result

print("\nTokenizing with metadata preservation...")
tokenized = dataset.map(
    tokenize_with_metadata,
    batched=True,
    remove_columns=["sequences"],  # Only remove raw sequences
    num_proc=32,
    desc="Tokenizing"
)

print(f"\nTokenized columns: {tokenized.column_names}")
print(f"Verify metadata is present above")

print("\nSaving...")
output_path = "/mnt/data/shyam/sarthak/SPARK_DAFT/processed_dataset_tokenized_with_metadata"
tokenized.save_to_disk(output_path)

print(f"\n{'='*80}")
print(f"DONE! Saved to: {output_path}")
print(f"{'='*80}")

# Verification
print("\nVerification - First record sample:")
print(f"Columns: {tokenized.column_names}")
print(f"First record keys: {tokenized[0].keys()}")
if 'sample_id' in tokenized[0]:
    print(f"sample_id preserved: {tokenized[0]['sample_id']}")
if 'variant_id' in tokenized[0]:
    print(f"variant_id preserved: {tokenized[0]['variant_id']}")
print(f"input_ids length: {len(tokenized[0]['input_ids'])}")

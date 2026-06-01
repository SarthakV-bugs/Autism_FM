#!/usr/bin/env python3

"""
tokenize_dataset.py

Prepare tokenized dataset WITH metadata for embedding extraction.

Optimized for very large FASTA datasets (~10M+ sequences).

Pipeline:
    FASTA files (sharded)
        ↓
    stream sequences + parse metadata
        ↓
    HuggingFace Dataset.from_generator
        ↓
    tokenize with NT tokenizer
        ↓
    save tokenized dataset to disk

Key improvements:
- Streaming FASTA loading (no huge RAM usage)
- Faster tokenizer configuration
- Controlled multiprocessing
- Works with shard directory structure
"""

import os
from tqdm import tqdm
from datasets import Dataset
from transformers import AutoTokenizer


# ============================================================
# CONFIGURATION
# ============================================================

# HuggingFace cache directories
BIG_DRIVE_PATH = "/mnt/data/shyam/sarthak/hf_cache/huggingface"

os.environ["HF_HOME"] = BIG_DRIVE_PATH
os.environ["HF_DATASETS_CACHE"] = os.path.join(BIG_DRIVE_PATH, "datasets")
os.environ["TMPDIR"] = os.path.join(BIG_DRIVE_PATH, "tmp")

os.makedirs(os.environ["TMPDIR"], exist_ok=True)

# Model used for tokenization
MODEL_NAME = "InstaDeepAI/nucleotide-transformer-500m-human-ref"

# Input FASTA directory (supports shard directories)
FASTA_DIR = "/mnt/data/shyam/sarthak/SPARK_DAFT/category1_test/fasta_flank512"

# Output HuggingFace dataset path
OUTPUT_PATH = "/mnt/data/shyam/sarthak/SPARK_DAFT/dataset_tokenized_flank512"

# Number of CPU workers for tokenization
NUM_PROC = min(8, os.cpu_count())


# ============================================================
# FASTA HEADER PARSER
# ============================================================

def parse_fasta_header(header):
    """
    Parse FASTA header.

    Expected format:
    sample_name|gene_name|chrom:pos|range|reflen=X|allele=Y

    Returns metadata dictionary.
    """

    header = header.lstrip(">")
    parts = header.split("|")

    if len(parts) < 3:
        return None

    sample_id = parts[0]
    gene = parts[1]
    chrom_pos = parts[2]

    # Extract chromosome and position
    if ":" in chrom_pos:
        chromosome, pos_str = chrom_pos.split(":")
        try:
            position = int(pos_str)
        except ValueError:
            position = 0
    else:
        chromosome = chrom_pos
        position = 0

    return {
        "sample_id": sample_id,
        "variant_id": header,
        "gene": gene,
        "chromosome": chromosome,
        "position": position
    }


# ============================================================
# FASTA GENERATOR (STREAMING)
# ============================================================

def fasta_generator(fasta_dir):
    """
    Stream FASTA sequences from disk.

    This avoids loading millions of sequences into RAM.
    """

    for root, dirs, files in os.walk(fasta_dir):

        for fname in sorted(files):

            if not fname.endswith(".fa"):
                continue

            path = os.path.join(root, fname)

            with open(path) as f:

                header = None
                seq_chunks = []

                for line in f:

                    line = line.strip()

                    if line.startswith(">"):

                        # Save previous sequence
                        if header and seq_chunks:

                            metadata = parse_fasta_header(header)

                            if metadata:
                                metadata["sequences"] = "".join(seq_chunks).upper()
                                yield metadata

                        header = line
                        seq_chunks = []

                    else:
                        seq_chunks.append(line)

                # Save final sequence
                if header and seq_chunks:

                    metadata = parse_fasta_header(header)

                    if metadata:
                        metadata["sequences"] = "".join(seq_chunks).upper()
                        yield metadata


# ============================================================
# CREATE HUGGINGFACE DATASET
# ============================================================

print("[INFO] Creating dataset from FASTA generator...")

dataset = Dataset.from_generator(
    lambda: fasta_generator(FASTA_DIR)
)

print(f"[INFO] Dataset created")
print(f"[INFO] Columns: {dataset.column_names}")
print(f"[INFO] Example record:")
print(dataset[0])


# ============================================================
# LOAD TOKENIZER
# ============================================================

print("[INFO] Loading Nucleotide Transformer tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)


# ============================================================
# TOKENIZATION FUNCTION
# ============================================================

def tokenize_with_metadata(batch):
    """
    Tokenize DNA sequences while preserving metadata.
    """

    tokenized = tokenizer(
        batch["sequences"],
        add_special_tokens=True,
        padding=False,
        truncation=False
    )

    return {
        "input_ids": tokenized["input_ids"],
        "attention_mask": tokenized["attention_mask"],

        # Preserve metadata
        "sample_id": batch["sample_id"],
        "variant_id": batch["variant_id"],
        "gene": batch["gene"],
        "chromosome": batch["chromosome"],
        "position": batch["position"]
    }


# ============================================================
# RUN TOKENIZATION
# ============================================================

print("[INFO] Tokenizing sequences...")

tokenized_dataset = dataset.map(
    tokenize_with_metadata,
    batched=True,
    batch_size=1000,
    num_proc=NUM_PROC,
    remove_columns=["sequences"],
    desc="Tokenizing dataset"
)

print("[INFO] Tokenization complete")
print("[INFO] Final dataset columns:")
print(tokenized_dataset.column_names)


# ============================================================
# SAVE DATASET
# ============================================================

print(f"[INFO] Saving dataset to disk: {OUTPUT_PATH}")

tokenized_dataset.save_to_disk(OUTPUT_PATH)

print("\n" + "=" * 70)
print("[SUCCESS] Dataset prepared for embedding extraction")
print(f"Path: {OUTPUT_PATH}")
print(f"Records: {len(tokenized_dataset):,}")
print("=" * 70 + "\n")

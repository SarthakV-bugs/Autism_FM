"""
Prepare tokenized dataset WITH metadata for embedding extraction
This script:
1. Loads FASTA files
2. Parses headers for all metadata
3. Tokenizes sequences
4. Saves everything together
"""

import os
import glob
from tqdm import tqdm
from datasets import Dataset
from transformers import AutoTokenizer

# ============================================================================
# CONFIG
# ============================================================================
BIG_DRIVE_PATH = "/mnt/data/shyam/sarthak/hf_cache/huggingface"
os.environ["HF_HOME"] = BIG_DRIVE_PATH
os.environ["HF_DATASETS_CACHE"] = os.path.join(BIG_DRIVE_PATH, "datasets")
os.environ["TMPDIR"] = os.path.join(BIG_DRIVE_PATH, "tmp")
os.makedirs(os.environ["TMPDIR"], exist_ok=True)

MODEL_NAME = "InstaDeepAI/nucleotide-transformer-500m-human-ref"
FASTA_DIR = "/mnt/data/shyam/sarthak/SPARK_DAFT/category1_test/fasta"
OUTPUT_PATH = "/mnt/data/shyam/sarthak/SPARK_DAFT/dataset_tokenized"


# ============================================================================
# STEP 1: Load FASTA with Metadata Parsing
# ============================================================================
def parse_fasta_header(header):
    """
    Parse FASTA header: sample_name|gene_name|chrom:pos|range|reflen=X|allele=Y
    Returns dict with parsed metadata
    """
    header = header.lstrip('>')
    parts = header.split('|')

    if len(parts) < 3:
        return None  # Skip malformed headers

    sample_id = parts[0]
    gene = parts[1]
    chrom_pos = parts[2]

    # Parse chromosome and position
    if ':' in chrom_pos:
        chromosome, pos_str = chrom_pos.split(':')
        try:
            position = int(pos_str)
        except ValueError:
            position = 0
    else:
        chromosome = chrom_pos
        position = 0

    # Create unique variant ID
    variant_id = header  # Keep full header as unique identifier

    return {
        'sample_id': sample_id,
        'variant_id': variant_id,
        'gene': gene,
        'chromosome': chromosome,
        'position': position
    }


def load_fasta_with_metadata(fasta_dir):
    """Load all FASTA files and extract sequences WITH metadata"""
    records = []

    fasta_files = []
    for root, dirs, files in os.walk(fasta_dir):
        for fname in sorted(files):
            if fname.endswith('.fa'):
                fasta_files.append(os.path.join(root, fname))

    print(f"[INFO] Found {len(fasta_files)} FASTA files")

    for fasta_file in tqdm(fasta_files, desc="Loading FASTA files"):
        with open(fasta_file) as f:
            current_header = None
            current_seq = []

            for line in f:
                line = line.strip()
                if line.startswith('>'):
                    # Save previous record
                    if current_header and current_seq:
                        metadata = parse_fasta_header(current_header)
                        if metadata:
                            metadata['sequences'] = ''.join(current_seq).upper()
                            records.append(metadata)

                    # Start new record
                    current_header = line
                    current_seq = []
                else:
                    current_seq.append(line)

            # Save last record
            if current_header and current_seq:
                metadata = parse_fasta_header(current_header)
                if metadata:
                    metadata['sequences'] = ''.join(current_seq).upper()
                    records.append(metadata)

    return records


# ============================================================================
# STEP 2: Create Dataset with Metadata
# ============================================================================
print("[INFO] Loading FASTA files with metadata parsing...")
records = load_fasta_with_metadata(FASTA_DIR)

print(f"[INFO] Loaded {len(records):,} sequences")

# Create HuggingFace dataset
print("[INFO] Creating HuggingFace dataset...")
dataset = Dataset.from_dict({
    'sample_id': [r['sample_id'] for r in records],
    'variant_id': [r['variant_id'] for r in records],
    'gene': [r['gene'] for r in records],
    'chromosome': [r['chromosome'] for r in records],
    'position': [r['position'] for r in records],
    'sequences': [r['sequences'] for r in records]
})

print(f"[INFO] Dataset columns: {dataset.column_names}")
print(f"[INFO] Sample record:")
print(dataset[0])

# ============================================================================
# STEP 3: Tokenize While Preserving Metadata
# ============================================================================
print("[INFO] Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)


def tokenize_with_metadata(batch):
    """Tokenize sequences but keep all metadata columns"""
    tokenized = tokenizer(
        batch["sequences"],
        truncation=True,
        max_length=2048,
        padding=False,
        return_special_tokens_mask=True
    )

    # Return tokenized outputs + preserve all metadata
    return {
        'input_ids': tokenized['input_ids'],
        'attention_mask': tokenized['attention_mask'],
        'special_tokens_mask': tokenized['special_tokens_mask'],
        # Preserve metadata
        'sample_id': batch['sample_id'],
        'variant_id': batch['variant_id'],
        'gene': batch['gene'],
        'chromosome': batch['chromosome'],
        'position': batch['position']
    }


print("[INFO] Tokenizing with metadata preservation...")
tokenized_dataset = dataset.map(
    tokenize_with_metadata,
    batched=True,
    remove_columns=['sequences'],  # Only remove raw sequences
    num_proc=32,
    desc="Tokenizing"
)

print(f"[INFO] Tokenized dataset columns: {tokenized_dataset.column_names}")

# ============================================================================
# STEP 4: Save
# ============================================================================
print(f"[INFO] Saving to {OUTPUT_PATH}...")
tokenized_dataset.save_to_disk(OUTPUT_PATH)

print(f"\n{'=' * 80}")
print(f"[SUCCESS] Dataset prepared for embedding extraction!")
print(f"  Path: {OUTPUT_PATH}")
print(f"  Columns: {tokenized_dataset.column_names}")
print(f"  Records: {len(tokenized_dataset):,}")
print(f"\n[NEXT] Update embedding_prod.py:")
print(f'  DATASET_PATH = "{OUTPUT_PATH}"')
print(f"{'=' * 80}\n")

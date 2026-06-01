"""
Domain Adaptive Fine-Tuning (DAFT) for NT-500M-Human-Ref on AUTISM gVCF sequences
FIXED VERSION with:
- Proper dataset persistence using save_to_disk()
- Correct generator implementation
- No hardcoded cache paths
- Robust recovery logic
"""
import os
import torch
import datasets
from datasets import Dataset, load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer
)
from transformers.utils import logging as hf_logging

# ============================================================================
# 1. REDIRECT ALL CACHES TO THE 186TB DRIVE
# ============================================================================
BIG_DRIVE_PATH = "/mnt/data/shyam/sarthak/hf_cache/huggingface"
os.environ["HF_HOME"] = BIG_DRIVE_PATH
os.environ["HF_DATASETS_CACHE"] = os.path.join(BIG_DRIVE_PATH, "datasets")
os.environ["TMPDIR"] = os.path.join(BIG_DRIVE_PATH, "tmp")
os.makedirs(os.environ["TMPDIR"], exist_ok=True)

# ============================================================================
# 2. DISTRIBUTED TRAINING: SILENCE NON-PRIMARY RANKS
# ============================================================================
local_rank = int(os.environ.get("LOCAL_RANK", -1))
if local_rank != 0 and local_rank != -1:
    datasets.utils.logging.disable_progress_bar()
    hf_logging.disable_progress_bar()
    import builtins
    builtins.print = lambda *args, **kwargs: None

# ============================================================================
# 3. CONFIGURATION
# ============================================================================
MODEL_NAME = "InstaDeepAI/nucleotide-transformer-500m-human-ref"
FASTA_DIR = "/mnt/data/shyam/sarthak/SPARK_DAFT/category1_test/fasta"
OUTPUT_DIR = "/mnt/data/shyam/sarthak/SPARK_DAFT/checkpoints/NT500_SFARI_20k_V1"

# CRITICAL: Explicit dataset save path (prevents re-indexing on every run)
DATASET_SAVE_PATH = "/mnt/data/shyam/sarthak/SPARK_DAFT/processed_dataset_tokenized"

MAX_LENGTH = 2048
MLM_PROB = 0.15
BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 2
NUM_EPOCHS = 3
LEARNING_RATE = 5e-5

# ============================================================================
# 4. FASTA PARSING GENERATOR (FIXED)
# ============================================================================
def parse_fasta_generator(dir_path):
    """
    Generator that yields one dict per sequence window.
    Handles shard subdirectories and multi-sequence FASTA files.
    
    Yields:
        dict with keys: 'sequences', 'sample_id', 'variant_id'
    """
    file_count = 0
    seq_count = 0
    
    for root, dirs, files in os.walk(dir_path):
        for fname in sorted(files):
            if not fname.endswith(".fa"):
                continue
            
            file_count += 1
            sample_name = fname.rsplit(".", 1)[0]  # Remove .fa extension
            fpath = os.path.join(root, fname)
            
            with open(fpath) as f:
                seq_buffer = []
                header = ""
                
                for line in f:
                    line = line.strip()
                    if line.startswith(">"):
                        # Yield previous sequence if exists
                        if seq_buffer:
                            seq_count += 1
                            yield {
                                "sequences": "".join(seq_buffer).upper(),
                                "sample_id": sample_name,
                                "variant_id": header
                            }
                            seq_buffer = []
                        header = line[1:]  # Remove '>' prefix
                    elif line:
                        seq_buffer.append(line)
                
                # Don't forget last sequence in file
                if seq_buffer:
                    seq_count += 1
                    yield {
                        "sequences": "".join(seq_buffer).upper(),
                        "sample_id": sample_name,
                        "variant_id": header
                    }
    
    if local_rank <= 0:  # Only print on main process
        print(f"[INFO] Generator processed {file_count} files, yielded {seq_count} sequences")

# ============================================================================
# 5. TOKENIZATION FUNCTION
# ============================================================================
def tokenize(batch):
    """Tokenize sequences using 6-mer k-mers"""
    return tokenizer(
        batch["sequences"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,
        return_special_tokens_mask=True
    )

# ============================================================================
# 6. MAIN EXECUTION
# ============================================================================
if __name__ == "__main__":
    print("[INFO] Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME, trust_remote_code=True)

    # Fix vocab size mismatch (4105 -> 4107)
    if len(tokenizer) != model.config.vocab_size:
        print(f"[FIX] Resizing model embeddings: {model.config.vocab_size} -> {len(tokenizer)}")
        model.resize_token_embeddings(len(tokenizer))
        
        # Resize bias vector if it exists
        if hasattr(model, 'lm_head') and hasattr(model.lm_head, 'bias'):
            old_bias = model.lm_head.bias.data
            new_bias = torch.zeros(len(tokenizer), dtype=old_bias.dtype, device=old_bias.device)
            new_bias[:len(old_bias)] = old_bias
            model.lm_head.bias = torch.nn.Parameter(new_bias)

    # ========================================================================
    # 7. DATASET LOADING WITH ROBUST RECOVERY
    # ========================================================================
    import glob
    dataset = None
    
    # First, try loading from explicit save path (full dataset structure)
    if os.path.exists(DATASET_SAVE_PATH):
        print(f"[RECOVERY] Loading pre-processed dataset from {DATASET_SAVE_PATH}")
        try:
            # Check if it's a proper dataset directory (has state.json)
            if os.path.exists(os.path.join(DATASET_SAVE_PATH, "state.json")):
                dataset = load_from_disk(DATASET_SAVE_PATH)
                print(f"[SUCCESS] Loaded {len(dataset)} sequences from disk (skipped 3-hour indexing!)")
            else:
                print("[INFO] Path exists but missing state.json, trying arrow files...")
                raise FileNotFoundError("Not a proper dataset directory")
        except Exception as e:
            print(f"[ERROR] Failed to load saved dataset: {e}")
            dataset = None
    
    # Second, try loading arrow files directly from HF cache
    ARROW_FILES_PATH = "/mnt/data/shyam/sarthak/hf_cache/huggingface/datasets/generator/default-607d8295dc7e4310/0.0.0/generator-train-*.arrow"
    if dataset is None:
        cache_dir = os.environ["HF_DATASETS_CACHE"]
        generator_cache = os.path.join(cache_dir, "generator")
        
        if os.path.exists(generator_cache):
            print(f"[SEARCH] Looking for arrow files in {generator_cache}...")
            try:
                # Find most recent cache directory
                cache_dirs = [
                    os.path.join(generator_cache, d) 
                    for d in os.listdir(generator_cache) 
                    if d.startswith("default-")
                ]
                if cache_dirs:
                    latest_cache = max(cache_dirs, key=os.path.getmtime)
                    version_dir = os.path.join(latest_cache, "0.0.0")
                    
                    # Look for arrow files
                    arrow_pattern = os.path.join(version_dir, "generator-train-*.arrow")
                    arrow_files = sorted(glob.glob(arrow_pattern))
                    
                    if arrow_files:
                        print(f"[FOUND] {len(arrow_files)} arrow shards in {version_dir}")
                        print(f"[INFO] Loading directly from arrow files...")
                        
                        # Load using HF's arrow dataset loader
                        dataset = datasets.load_dataset(
                            "arrow",
                            data_files=arrow_files,
                            split="train"
                        )
                        print(f"[SUCCESS] Loaded {len(dataset):,} sequences from arrow cache!")
                        
                        # Save to explicit path for next time (this creates proper structure)
                        print(f"[INFO] Saving to {DATASET_SAVE_PATH} for instant loading next time...")
                        dataset.save_to_disk(DATASET_SAVE_PATH)
                        print("[SUCCESS] Dataset saved with proper structure!")
            except Exception as e:
                print(f"[WARNING] Could not load from arrow cache: {e}")
                import traceback
                traceback.print_exc()
                dataset = None

    # Build dataset from scratch if all recovery attempts failed
    if dataset is None:
        print(f"[INFO] Building dataset from FASTA files in {FASTA_DIR}")
        print("[INFO] This will take ~3 hours for 10.9M sequences...")
        
        dataset = Dataset.from_generator(
            parse_fasta_generator,
            gen_kwargs={"dir_path": FASTA_DIR},
            cache_dir=os.environ["HF_DATASETS_CACHE"]
        )
        
        print(f"[INFO] Dataset created with {len(dataset)} sequences")
        print(f"[INFO] Saving to {DATASET_SAVE_PATH} for future runs...")
        
        try:
            dataset.save_to_disk(DATASET_SAVE_PATH)
            print("[SUCCESS] Dataset saved! Future runs will skip the 3-hour indexing.")
        except Exception as e:
            print(f"[WARNING] Could not save dataset: {e}")
            print("[WARNING] You may need to rebuild on next run")

    # ========================================================================
    # 8. TRAIN/TEST SPLIT
    # ========================================================================
    # ========================================================================
    # 8. TRAIN/TEST SPLIT (NO CACHING - PURE IN-MEMORY)
    # ========================================================================
    from datasets import DatasetDict
    import random

    print("[INFO] Creating train/test split (90/10) - no caching...")
    n = len(dataset)

    # Generate split indices
    rng = random.Random(42)
    indices = list(range(n))
    rng.shuffle(indices)

    split_idx = int(0.9 * n)
    train_indices = indices[:split_idx]
    test_indices = indices[split_idx:]

    print(f"[INFO] Train: {len(train_indices):,} | Test: {len(test_indices):,}")

    # Create splits WITHOUT triggering cache writes
    dataset = DatasetDict({
        "train": dataset.select(train_indices),
        "test": dataset.select(test_indices)
    })

    # ========================================================================
    # 9. TOKENIZATION
    # ========================================================================
    print("[INFO] Tokenizing sequences (using 32 CPU cores)...")
    tokenized_dataset = dataset.map(
        tokenize,
        batched=True,
        remove_columns=["sequences"],
        num_proc=32,
        desc="Tokenizing"
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=MLM_PROB
    )

    # ========================================================================
    # 10. TRAINING CONFIGURATION
    # ========================================================================
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        warmup_steps=500,
        lr_scheduler_type="cosine",
        logging_steps=50,
        eval_strategy="steps",
        eval_steps=250,
        save_steps=500,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        bf16=True,  # Optimized for A100 GPUs
        dataloader_num_workers=8,
        dataloader_pin_memory=True,
        report_to="tensorboard",
        seed=42,
    )

    # ========================================================================
    # 11. TRAINER INITIALIZATION
    # ========================================================================
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["test"],
        data_collator=data_collator
    )

    # ========================================================================
    # 12. TRAINING
    # ========================================================================
    print("[INFO] Starting DAFT training on 4x A100 GPUs...")
    print(f"[INFO] Effective batch size: {BATCH_SIZE * GRAD_ACCUM_STEPS * 4} (across 4 GPUs)")
    
    trainer.train()

    # ========================================================================
    # 13. SAVE FINAL MODEL
    # ========================================================================
    final_path = os.path.join(OUTPUT_DIR, "final_model")
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    
    print(f"\n{'='*80}")
    print(f"[SUCCESS] Training complete!")
    print(f"[SUCCESS] Model saved to: {final_path}")
    print(f"{'='*80}\n")

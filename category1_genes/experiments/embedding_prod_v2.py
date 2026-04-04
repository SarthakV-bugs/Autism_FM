"""
Extract embeddings from NT-500M model using PRE-TOKENIZED dataset
PRODUCTION VERSION: Multi-GPU with full monitoring and checkpoint support

Features:
✅ Multi-GPU DataParallel inference
✅ Checkpoint/resume capability
✅ Memory leak detection
✅ ETA calculation with adaptive smoothing
✅ Stability monitoring (GPU health, throughput)
✅ Clean modular architecture

Usage:
  python extract_embeddings_production.py --num_gpus 4 --batch_size 32

Resume after crash:
  python extract_embeddings_production.py --num_gpus 4 --batch_size 32 --resume
"""

import os
import sys
import h5py
import torch
import numpy as np
import json
import time
import gc
import argparse
from tqdm import tqdm
from collections import defaultdict, deque
from transformers import AutoTokenizer, AutoModel
from datasets import load_from_disk
from datetime import datetime, timedelta
from pathlib import Path

# ============================================================================
# CACHE CONFIGURATION
# ============================================================================
BIG_DRIVE_PATH = "/mnt/data/shyam/sarthak/hf_cache/huggingface"
os.environ["HF_HOME"] = BIG_DRIVE_PATH
os.environ["HF_DATASETS_CACHE"] = os.path.join(BIG_DRIVE_PATH, "datasets")
os.environ["TMPDIR"] = os.path.join(BIG_DRIVE_PATH, "tmp")
os.makedirs(os.environ["TMPDIR"], exist_ok=True)

# ============================================================================
# CONFIG
# ============================================================================
MODEL_NAME = "InstaDeepAI/nucleotide-transformer-500m-human-ref"
DATASET_PATH = "/mnt/data/shyam/sarthak/SPARK_DAFT/dataset_tokenized"
OUTPUT_DIR = "/mnt/data/shyam/sarthak/embeddings_output"
OUTPUT_FILE = "variant_embeddings_production.h5"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================================
# CHECKPOINT MANAGER
# ============================================================================
class CheckpointManager:
    """Manages checkpoint save/load for resume capability"""

    def __init__(self, checkpoint_path):
        self.checkpoint_path = checkpoint_path
        self.data = self._load()

    def _load(self):
        """Load existing checkpoint or create new"""
        if os.path.exists(self.checkpoint_path):
            with open(self.checkpoint_path, 'r') as f:
                data = json.load(f)
                print(f"[CHECKPOINT] ✓ Loaded: {len(data['completed_samples'])} samples completed")
                return data
        return {
            'completed_samples': [],
            'start_time': time.time(),
            'last_update': time.time(),
            'total_variants_processed': 0
        }

    def is_completed(self, sample_id):
        """Check if sample already processed"""
        return sample_id in self.data['completed_samples']

    def mark_completed(self, sample_id, num_variants):
        """Mark sample as completed and save checkpoint"""
        self.data['completed_samples'].append(sample_id)
        self.data['last_update'] = time.time()
        self.data['total_variants_processed'] += num_variants
        self._save()

    def _save(self):
        """Persist checkpoint to disk"""
        with open(self.checkpoint_path, 'w') as f:
            json.dump(self.data, f, indent=2)

    def get_completed_count(self):
        """Return number of completed samples"""
        return len(self.data['completed_samples'])

    def cleanup(self):
        """Remove checkpoint file after successful completion"""
        if os.path.exists(self.checkpoint_path):
            os.remove(self.checkpoint_path)
            print(f"[CHECKPOINT] ✓ Removed (processing complete)")


# ============================================================================
# MEMORY MONITOR
# ============================================================================
class MemoryMonitor:
    """Detects memory leaks and tracks GPU memory health"""

    def __init__(self, num_gpus, leak_threshold_mb=100):
        self.num_gpus = num_gpus
        self.leak_threshold_mb = leak_threshold_mb
        self.baseline = {}
        self.history = defaultdict(deque)  # Per-GPU memory history
        self.leak_detected = False

        # Establish baseline
        self._capture_baseline()

    def _capture_baseline(self):
        """Capture initial memory state after model loading"""
        for gpu_id in range(self.num_gpus):
            allocated = torch.cuda.memory_allocated(gpu_id) / 1e6  # MB
            self.baseline[gpu_id] = allocated

    def check(self):
        """Check current memory state and detect leaks"""
        stats = {}

        for gpu_id in range(self.num_gpus):
            allocated = torch.cuda.memory_allocated(gpu_id) / 1e6  # MB
            reserved = torch.cuda.memory_reserved(gpu_id) / 1e6

            # Track history (last 100 measurements)
            self.history[gpu_id].append(allocated)
            if len(self.history[gpu_id]) > 100:
                self.history[gpu_id].popleft()

            # Calculate drift from baseline
            drift = allocated - self.baseline[gpu_id]

            # Leak detection: sustained growth over threshold
            leak = False
            if len(self.history[gpu_id]) >= 20:
                recent_avg = np.mean(list(self.history[gpu_id])[-20:])
                early_avg = np.mean(list(self.history[gpu_id])[:20])
                if (recent_avg - early_avg) > self.leak_threshold_mb:
                    leak = True
                    self.leak_detected = True

            stats[gpu_id] = {
                'allocated_mb': allocated,
                'reserved_mb': reserved,
                'drift_mb': drift,
                'leak_detected': leak
            }

        return stats

    def force_cleanup(self):
        """Aggressive memory cleanup"""
        gc.collect()
        torch.cuda.empty_cache()
        for gpu_id in range(self.num_gpus):
            torch.cuda.reset_peak_memory_stats(gpu_id)


# ============================================================================
# STABILITY MONITOR
# ============================================================================
class StabilityMonitor:
    """Monitors processing stability and performance"""

    def __init__(self, window_size=50):
        self.window_size = window_size
        self.batch_times = deque(maxlen=window_size)
        self.throughput_history = deque(maxlen=window_size)
        self.start_time = time.time()
        self.samples_processed = 0
        self.variants_processed = 0

    def record_batch(self, batch_size, elapsed_time):
        """Record batch processing metrics"""
        self.batch_times.append(elapsed_time)
        throughput = batch_size / elapsed_time if elapsed_time > 0 else 0
        self.throughput_history.append(throughput)

    def record_sample(self, num_variants):
        """Record sample completion"""
        self.samples_processed += 1
        self.variants_processed += num_variants

    def get_stats(self):
        """Calculate stability metrics"""
        if not self.batch_times:
            return None

        avg_batch_time = np.mean(self.batch_times)
        batch_time_std = np.std(self.batch_times)
        avg_throughput = np.mean(self.throughput_history)

        # Coefficient of variation (stability indicator)
        cv = batch_time_std / avg_batch_time if avg_batch_time > 0 else 0

        # Classify stability
        if cv < 0.1:
            stability = "EXCELLENT"
        elif cv < 0.3:
            stability = "GOOD"
        elif cv < 0.5:
            stability = "FAIR"
        else:
            stability = "UNSTABLE"

        return {
            'avg_batch_time': avg_batch_time,
            'batch_time_std': batch_time_std,
            'avg_throughput': avg_throughput,
            'stability': stability,
            'cv': cv,
            'total_samples': self.samples_processed,
            'total_variants': self.variants_processed
        }

    def estimate_eta(self, remaining_samples):
        """Estimate time to completion"""
        if not self.samples_processed or remaining_samples == 0:
            return None

        elapsed = time.time() - self.start_time
        rate = self.samples_processed / elapsed  # samples per second
        eta_seconds = remaining_samples / rate

        return {
            'eta_seconds': eta_seconds,
            'eta_human': str(timedelta(seconds=int(eta_seconds))),
            'completion_time': datetime.now() + timedelta(seconds=eta_seconds)
        }


# ============================================================================
# ARGUMENT PARSING
# ============================================================================
def parse_args():
    parser = argparse.ArgumentParser(description='Production embedding extraction')
    parser.add_argument('--num_gpus', type=int, default=None,
                        help='Number of GPUs (auto-detect if None)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size per GPU')
    parser.add_argument('--output_file', type=str, default=OUTPUT_FILE,
                        help='Output HDF5 filename (saved in OUTPUT_DIR)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from checkpoint if exists')
    parser.add_argument('--memory_check_interval', type=int, default=50,
                        help='Check memory every N batches')
    parser.add_argument('--verbose', action='store_true',
                        help='Print detailed monitoring stats')
    return parser.parse_args()


# ============================================================================
# DEVICE SETUP
# ============================================================================
def setup_device(num_gpus=None):
    """Initialize GPU devices"""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available!")

    if num_gpus is None:
        num_gpus = torch.cuda.device_count()

    print(f"[GPU] Available: {torch.cuda.device_count()}, Using: {num_gpus}")
    for i in range(num_gpus):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {props.name} ({props.total_memory / 1e9:.1f} GB)")

    return num_gpus


# ============================================================================
# MODEL LOADING
# ============================================================================
def load_model(model_name, num_gpus):
    """Load model with multi-GPU support"""
    print(f"[MODEL] Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_name, trust_remote_code=True)

    model = model.to("cuda:0").eval().to(torch.bfloat16)

    if num_gpus > 1:
        model = torch.nn.DataParallel(model, device_ids=list(range(num_gpus)))
        print(f"[MODEL] ✓ DataParallel across {num_gpus} GPUs")

    torch.set_grad_enabled(False)
    return model, tokenizer


# ============================================================================
# DATA UTILITIES
# ============================================================================
def parse_metadata(variant_id):
    """Extract gene, chr, pos from variant ID"""
    parts = variant_id.split('|')
    gene = parts[1] if len(parts) > 1 else "UNKNOWN"
    chr_pos = parts[2] if len(parts) > 2 else "chr0:0"
    chromosome = chr_pos.split(':')[0]
    position = int(chr_pos.split(':')[1]) if ':' in chr_pos else 0
    return gene, chromosome, position


def prepare_batch(batch_input_ids, batch_attention_masks, tokenizer):
    """Prepare padded batch for inference"""
    max_len = max(len(ids) for ids in batch_input_ids)

    padded_input_ids = []
    padded_attention_masks = []

    for ids, mask in zip(batch_input_ids, batch_attention_masks):

        ##after with_format, arrow is converted directly into tensors, so we need lists
        ids = ids.tolist()
        mask = mask.tolist()

        pad_len = max_len - len(ids)
        padded_input_ids.append(ids + [tokenizer.pad_token_id] * pad_len)
        padded_attention_masks.append(mask + [0] * pad_len)

    return {
        'input_ids': torch.tensor(padded_input_ids, dtype=torch.long, device="cuda:0"),
        'attention_mask': torch.tensor(padded_attention_masks, dtype=torch.long, device="cuda:0")
    }


# ============================================================================
# DATASET LOADING
# ============================================================================
def load_and_organize_dataset(dataset_path, checkpoint_manager):
    """Load dataset and organize by sample, filtering completed samples"""
    print(f"[DATA] Loading dataset from {dataset_path}...")
    dataset = load_from_disk(dataset_path)

    ##change to prevent python list -> npy -> tensor conversion
    dataset = dataset.with_format(
        "torch",
        columns=["input_ids", "attention_mask"],
        output_all_columns = True
    )

    print(f"[DATA] ✓ Loaded {len(dataset):,} sequences")

    print("[DATA] Organizing by sample...")
    sample_data = defaultdict(list)
    for idx, record in enumerate(tqdm(dataset, desc="Indexing")):
        sample_id = record.get('sample_id')
        if sample_id is None:
            raise ValueError(f"Missing 'sample_id' in dataset! Re-tokenize with metadata preservation.")

        variant_id = record.get('variant_id', f'variant_{idx}')

        sample_data[sample_id].append({
            'idx': idx,
            'variant_id': variant_id,
            'record': record
        })

    # Filter completed samples
    all_samples = sorted(sample_data.keys())
    remaining_samples = [s for s in all_samples if not checkpoint_manager.is_completed(s)]

    completed_count = checkpoint_manager.get_completed_count()
    print(f"[DATA] Total samples: {len(all_samples)}")
    print(f"[DATA] Completed: {completed_count}")
    print(f"[DATA] Remaining: {len(remaining_samples)}")

    return sample_data, remaining_samples, all_samples


# ============================================================================
# HDF5 MANAGEMENT
# ============================================================================
def open_hdf5(output_path, num_gpus):
    """Open or create HDF5 file with proper structure"""
    mode = 'a' if os.path.exists(output_path) else 'w'
    hf = h5py.File(output_path, mode)

    if mode == 'w':
        print(f"[HDF5] Creating new file: {output_path}")
        hf.create_group("samples")
        hf.create_group("index")
        hf.attrs['model'] = 'NT-500M-Human-Ref'
        hf.attrs['date_created'] = datetime.now().isoformat()
        hf.attrs['embedding_dim'] = 1280
        hf.attrs['num_gpus'] = num_gpus
    else:
        print(f"[HDF5] Resuming existing file: {output_path}")

    return hf


def save_sample_to_hdf5(hf, sample_id, embeddings, variant_ids, genes, chromosomes, positions):
    """Save sample data to HDF5"""
    samples_group = hf["samples"]

    # Remove if exists (overwrite)
    if sample_id in samples_group:
        del samples_group[sample_id]

    sample_group = samples_group.create_group(sample_id)
    ##changed the float size from 32 to 16
    sample_group.create_dataset("embeddings", data=embeddings, dtype='float16',
                                compression="gzip", compression_opts=4)
    sample_group.create_dataset("variant_ids",
                                data=np.array(variant_ids, dtype=h5py.string_dtype(encoding='utf-8')))
    sample_group.create_dataset("genes",
                                data=np.array(genes, dtype=h5py.string_dtype(encoding='utf-8')))
    sample_group.create_dataset("chromosomes",
                                data=np.array(chromosomes, dtype=h5py.string_dtype(encoding='utf-8')))
    sample_group.create_dataset("positions", data=np.array(positions, dtype='int64'))

    hf.flush()  # Ensure data persisted


def finalize_hdf5(hf):
    """Update index and metadata"""
    samples_group = hf["samples"]
    index_group = hf["index"]

    all_sample_ids = sorted(samples_group.keys())
    all_num_variants = [len(samples_group[sid]["variant_ids"]) for sid in all_sample_ids]

    # Clear existing index
    for key in list(index_group.keys()):
        del index_group[key]

    # Write new index
    index_group.create_dataset("sample_ids",
                               data=np.array(all_sample_ids, dtype=h5py.string_dtype(encoding='utf-8')))
    index_group.create_dataset("num_variants", data=np.array(all_num_variants, dtype='int32'))

    hf.attrs['total_samples'] = len(all_sample_ids)
    hf.attrs['total_variants'] = sum(all_num_variants)
    hf.attrs['last_updated'] = datetime.now().isoformat()


# ============================================================================
# SAMPLE PROCESSING
# ============================================================================
def process_sample(model, tokenizer, variant_entries, effective_batch_size,
                   memory_monitor, stability_monitor, memory_check_interval):
    """Process single sample and return embeddings + metadata"""
    num_variants = len(variant_entries)

    variant_ids = []
    genes = []
    chromosomes = []
    positions = []
    all_embeddings = []

    batch_count = 0

    for batch_start in range(0, num_variants, effective_batch_size):
        batch_end = min(batch_start + effective_batch_size, num_variants)
        batch_entries = variant_entries[batch_start:batch_end]

        batch_input_ids = []
        batch_attention_masks = []

        for entry in batch_entries:
            record = entry['record']
            batch_input_ids.append(record['input_ids'])
            batch_attention_masks.append(record['attention_mask'])

            variant_ids.append(entry['variant_id'])
            gene, chrom, pos = parse_metadata(entry['variant_id'])
            genes.append(gene)
            chromosomes.append(chrom)
            positions.append(pos)

        # Prepare batch
        inputs = prepare_batch(batch_input_ids, batch_attention_masks, tokenizer)

        # Inference with timing
        batch_start_time = time.time()
        with torch.no_grad():
            outputs = model(**inputs)
            mask = inputs["attention_mask"].unsqueeze(-1).to(torch.bfloat16)
            embeddings = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1)
            all_embeddings.append(embeddings.float().cpu().numpy())

        batch_elapsed = time.time() - batch_start_time
        stability_monitor.record_batch(len(batch_entries), batch_elapsed)

        # Memory monitoring
        batch_count += 1
        if batch_count % memory_check_interval == 0:
            mem_stats = memory_monitor.check()
            if memory_monitor.leak_detected:
                print(f"[WARNING] Memory leak detected - forcing cleanup")
                memory_monitor.force_cleanup()

        # Cleanup
        if batch_count % 50 == 0:
            torch.cuda.empty_cache()
            gc.collect()

    # Concatenate embeddings
    sample_embeddings = np.vstack(all_embeddings)

    return sample_embeddings, variant_ids, genes, chromosomes, positions


# ============================================================================
# MAIN PROCESSING LOOP
# ============================================================================
def main():
    args = parse_args()

    # ========================================================================
    # INITIALIZATION
    # ========================================================================
    print(f"\n{'=' * 80}")
    print(f"PRODUCTION EMBEDDING EXTRACTION")
    print(f"{'=' * 80}\n")

    # Setup devices
    num_gpus = setup_device(args.num_gpus)
    effective_batch_size = args.batch_size * num_gpus

    # Load model
    model, tokenizer = load_model(MODEL_NAME, num_gpus)

    # Initialize managers
    output_path = os.path.join(OUTPUT_DIR, args.output_file)
    checkpoint_path = output_path.replace('.h5', '_checkpoint.json')

    checkpoint_manager = CheckpointManager(checkpoint_path)
    memory_monitor = MemoryMonitor(num_gpus)
    stability_monitor = StabilityMonitor()

    print(f"[CONFIG] Batch size per GPU: {args.batch_size}")
    print(f"[CONFIG] Effective batch size: {effective_batch_size}")
    print(f"[CONFIG] Output: {output_path}")
    print(f"[CONFIG] Memory check interval: {args.memory_check_interval} batches\n")

    # ========================================================================
    # LOAD DATASET
    # ========================================================================
    sample_data, remaining_samples, all_samples = load_and_organize_dataset(
        DATASET_PATH, checkpoint_manager
    )

    if not remaining_samples:
        print("[INFO] All samples already processed!")
        return

    # ========================================================================
    # OPEN HDF5
    # ========================================================================
    hf = open_hdf5(output_path, num_gpus)

    # ========================================================================
    # PROCESS SAMPLES
    # ========================================================================
    print(f"\n[PROCESSING] Starting extraction...")
    print(f"{'=' * 80}\n")

    try:
        for sample_id in tqdm(remaining_samples, desc="Samples"):
            variant_entries = sample_data[sample_id]
            num_variants = len(variant_entries)

            # Process sample
            embeddings, variant_ids, genes, chromosomes, positions = process_sample(
                model, tokenizer, variant_entries, effective_batch_size,
                memory_monitor, stability_monitor, args.memory_check_interval
            )

            # Save to HDF5
            save_sample_to_hdf5(hf, sample_id, embeddings, variant_ids,
                                genes, chromosomes, positions)

            # Update checkpoint
            checkpoint_manager.mark_completed(sample_id, num_variants)
            stability_monitor.record_sample(num_variants)

            # Print stats periodically
            if args.verbose and (stability_monitor.samples_processed % 10 == 0):
                stats = stability_monitor.get_stats()
                eta = stability_monitor.estimate_eta(len(remaining_samples) - stability_monitor.samples_processed)
                print(f"\n[STATS] Samples: {stats['total_samples']}, "
                      f"Variants: {stats['total_variants']:,}, "
                      f"Stability: {stats['stability']}")
                if eta:
                    print(f"[ETA] {eta['eta_human']} (completion: {eta['completion_time'].strftime('%H:%M:%S')})")

        # ====================================================================
        # FINALIZE
        # ====================================================================
        print(f"\n[FINALIZE] Updating index...")
        finalize_hdf5(hf)
        hf.close()

        checkpoint_manager.cleanup()

    except Exception as e:
        print(f"\n[ERROR] {str(e)}")
        hf.close()
        print(f"[INFO] Progress saved. Resume with --resume flag")
        raise

    # ========================================================================
    # SUMMARY
    # ========================================================================
    final_stats = stability_monitor.get_stats()
    mem_stats = memory_monitor.check()

    print(f"\n{'=' * 80}")
    print(f"EXTRACTION COMPLETE")
    print(f"{'=' * 80}")
    print(f"Output: {output_path}")
    print(f"File size: {os.path.getsize(output_path) / 1e9:.2f} GB")
    print(f"Total samples: {final_stats['total_samples']}")
    print(f"Total variants: {final_stats['total_variants']:,}")
    print(f"Avg throughput: {final_stats['avg_throughput']:.1f} variants/sec")
    print(f"Stability: {final_stats['stability']} (CV: {final_stats['cv']:.3f})")
    print(f"Memory leak detected: {'YES - Check logs' if memory_monitor.leak_detected else 'NO'}")
    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    main()
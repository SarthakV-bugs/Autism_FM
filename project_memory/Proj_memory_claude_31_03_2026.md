# SPARK DAFT - Variant Transformer Project Memory
# ================================================
# Use this to resume context in a new Claude conversation.
# Paste this entire file and say "resume from project memory".

## PROJECT OVERVIEW
Building a Transformer-based aggregator on SPARK ASD genomic data.
Goal: learn sample-level representations from per-variant NT embeddings
for ASD vs control classification, beating a mean-pooling baseline.

### Conceptual pipeline
NT embeddings (frozen, per variant, 1280-dim)
    ↓
create_transformer_dataset.py  →  processed_embeddings_1024.pt
    ↓
train.py (Transformer aggregator, CLS token)
    ↓
extract.py  →  sample_transformer_Aggr_1024.h5  (4935 × 1280)
    ↓
Downstream: LogisticRegression, UMAP, flank comparison

### What the transformer learns
- Each person has ~600-900 variants, each embedded as 1280-dim vector by NT
- Transformer with CLS token learns which variants matter and how they interact
- CLS output = sample-level representation = the scientific deliverable
- Compared against mean-pooling (treats all variants equally) as baseline

## SERVER
- Machine : GPU-Server01.ibab.ac.in
- GPUs    : 4 × A100 80GB (SHARED server — other users' jobs run simultaneously)
- RAM     : ~1TB
- User    : sarthak
- Env     : /home/sarthak/sarthak_env (python 3.10)
- Base dir: /mnt/data/shyam/sarthak/SPARK_DAFT/

## DATA
### Raw embeddings (HDF5)
- Path  : embeddings_flank1024/embeddings_flank1024_subset5k_merged.h5
- Shape : embeddings (3297123, 1280), chromosomes (3297123,), positions (3297123,)
- Index : index/sample_offsets (5001,), index/sample_ids (5000,)
- Flanks: 128, 256, 512, 1024 bp

### Mappings
- Path: aligned_5k_mappings.pkl
- Keys: master_ids, mappings (dict per flank), flank_files, dataset_keys, variant_counts

### Processed dataset
- Path  : processed_embeddings_1024.pt
- Format: list of 5000 dicts:
    embeddings  : float32 [1200, 1280]  MAX_LEN=1200, zero-padded
    mask        : bool    [1200]        True=real, False=padding
    sample_id   : str
    num_variants: int
- Size  : ~29GB
- Stats : mean~0, std~0.65, min~-9.2, max~18.0, padding=0.0 (clean)
- Sort  : variants sorted by (chrom, pos) using np.lexsort((pos_ints, chrom_ints))
  BUG FIXED: np.argsort on list of tuples → 2D index (WRONG)
  CORRECT  : np.lexsort((pos_ints, chrom_ints)) → clean 1D index

### Labels
- Path    : SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv
- Columns : subject_sp_id, asd (TRUE/FALSE)
- Mapping : TRUE→1, FALSE→0
- After matching: 4935 samples (ASD=2041, control=2894), 65 skipped

## CODEBASE
All files in: /mnt/data/shyam/sarthak/SPARK_DAFT/transformer_aggregation/

├── config.py                      # all hyperparameters
├── dataset.py                     # VariantDataset, collate_fn, load_label_map
├── model.py                       # VariantTransformer
├── train.py                       # training loop, 5-fold CV, logging
├── extract.py                     # save CLS representations → .h5
├── create_transformer_dataset.py  # one-time, already run
└── utils/
    ├── __init__.py
    └── data_loading.py            # DDP-safe staggered loader

## MODEL (model.py)
- Input proj    : LayerNorm(1280) → Linear(1280, 1280)
- CLS token     : learnable [1,1,1280], trunc_normal(std=0.02)
- Pos embedding : learnable [1,1201,1280], trunc_normal(std=0.02)
- Transformer   : 2 layers, 8 heads, dim_ff=2560, dropout=0.3
                  Pre-LN, GELU, batch_first=True, enable_nested_tensor=False
- Classifier    : LayerNorm → Linear(1280,640) → GELU → Dropout → Linear(640,2)
- Parameters    : 30,247,042
- Mask          : key_padding_mask = ~full_mask (True=IGNORE in PyTorch)
- Representation: CLS output after LayerNorm, before Linear (saved by extract.py)

## CONFIG — COMPLETED RUN (run 1, produced the results below)
CONFIG = {
    'embed_dim'      : 1280,
    'num_layers'     : 2,
    'num_heads'      : 8,
    'dim_feedforward': 2560,
    'dropout'        : 0.3,
    'max_len'        : 1200,
    'epochs'         : 40,
    'batch_size'     : 128,    # single GPU
    'lr'             : 3e-5,
    'weight_decay'   : 1e-4,
    'grad_clip'      : 1.0,
    'warmup_epochs'  : 5,
    'n_folds'        : 5,
    'seed'           : 42,
    'patience'       : 8,      # in train.py
}

## CONFIG — NEXT RUN (stronger regularisation)
CONFIG = {
    'embed_dim'      : 1280,
    'num_layers'     : 2,
    'num_heads'      : 8,
    'dim_feedforward': 2560,
    'dropout'        : 0.4,    # was 0.3
    'max_len'        : 1200,
    'epochs'         : 60,     # was 40
    'batch_size'     : 128,
    'lr'             : 6e-5,   # was 3e-5 — moderate increase
    'weight_decay'   : 3e-4,   # was 1e-4
    'grad_clip'      : 1.0,
    'warmup_epochs'  : 5,
    'n_folds'        : 5,
    'seed'           : 42,
    'patience'       : 12,     # was 8, in train.py
}
# Also add label_smoothing=0.1 to CrossEntropyLoss in train.py:
# criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

## RESULTS

### Mean-pooling baseline (already computed, separate script)
Flank  Accuracy       ROC-AUC        F1             PR-AUC
128    0.607±0.013    0.642±0.014    0.547±0.024    0.538
256    0.602±0.008    0.635±0.017    0.543±0.010    0.546
512    0.617±0.014    0.659±0.018    0.561±0.020    0.556
1024   0.619±0.012    0.666±0.014    0.562±0.022    0.563
→ Longer flanks consistently better (biological signal in DNA context)
→ 1024 bp is best flank

### Transformer results — Run 1 (flank 1024, single GPU, config above)
Fold 1: 0.6360  (early stop ep 28)
Fold 2: 0.6058
Fold 3: 0.6363
Fold 4: 0.6205
Fold 5: 0.6267
Mean AUC: 0.6251 ± 0.0113

### Comparison
Mean-pooling 1024:  0.666 ± 0.014
Transformer run 1:  0.625 ± 0.011  ← currently below baseline by ~0.04

### Why transformer is below baseline
- Train AUC peaked at ~0.62 before overfitting (ep 20-21)
- Model overfits: train AUC rises while val AUC drops after ep 20
- Mean-pooling uses pre-trained frozen embeddings + simple LR classifier
  (much less to learn); transformer learns everything end-to-end from 3948 samples
- Next run with stronger regularisation + label smoothing should close gap
- Also: transformer representations fed to LR classifier may outperform
  even if end-to-end AUC is lower — run extract.py + downstream classifier

## TRAINING DETAILS
### Single GPU (RECOMMENDED — zero NCCL issues)
cd /mnt/data/shyam/sarthak/SPARK_DAFT/transformer_aggregation
python train.py --no_ddp

### Multi-GPU (DDP — has ep9 hang issue, partially fixed)
torchrun --nproc_per_node=4 train.py
# Known issue: hangs at ep 9 — caused by collective mismatch between
# rank 0 val broadcast and other ranks entering backward pass
# Fix applied: dist.barrier() after val_tensor.tolist() in train loop
# Fix applied: device_id=torch.device(f'cuda:{LOCAL_RANK}') in init_process_group
# Status: not fully verified yet — use single GPU until confirmed

### Timing (single GPU, batch=128)
~45 seconds per epoch, ~35 min per fold, ~3 hours for full 5-fold run

### Key training implementation details
- Scheduler    : linear warmup (5 ep) → CosineAnnealingLR, eta_min=1e-6
- Loss         : CrossEntropyLoss + inverse-freq class weights
- Val          : rank 0 only evaluates, results broadcast to all ranks
- drop_last    : True on train loader (even batches across ranks)
- persistent_workers: True (prevents DataLoader worker exhaustion)
- GradScaler   : torch.amp.GradScaler('cuda') (not deprecated version)
- Logging      : transformer_runs/train_TIMESTAMP.log

## EXTRACTION
python extract.py --checkpoint transformer_runs/best_fold1.pt --flank 1024

Output: sample_transformer_Aggr_1024.h5
    representations : (4935, 1280)  ← CLS embeddings
    labels          : (4935,)
    sample_ids      : (4935,)
    prob_asd        : (4935,)

Load:
    import h5py
    with h5py.File('sample_transformer_Aggr_1024.h5', 'r') as f:
        reps   = f['representations'][:]
        labels = f['labels'][:]
        ids    = f['sample_ids'][:]

## DATA LOADING (utils/data_loading.py)
Strategy: staggered load (no barrier during I/O)
- Rank 0 loads immediately
- Rank k waits k×20 seconds before loading
- By rank 1's turn, file is in OS page cache → reads from RAM
- Single barrier AFTER all ranks finish loading
- Eliminates I/O contention and barrier timeout during disk reads

## ALL BUGS FIXED
1. np.argsort on tuples → 2D index → emb shape (708,2,1280)
   Fix: np.lexsort((pos_ints, chrom_ints))

2. DDP: 4 processes read 29GB simultaneously → I/O crash
   Fix: staggered load with page cache

3. share_memory_() per tensor → Too many open files (10000 fd's)
   Fix: stack into 2 big tensors, share those (2 fd's)

4. torchrun from wrong directory → train.py not found
   Fix: cd into transformer_aggregation/ first

5. NCCL timeout at ep 8 → Fix: timedelta(minutes=120)

6. Val DistributedSampler uneven split → NCCL hang
   Fix: rank 0 eval only + dist.broadcast()

7. int64 overflow in DDP param verify
   Fix: train_idx.tolist(), val_idx.tolist()

8. DataLoader worker exhaustion at ep 9
   Fix: persistent_workers=True

9. Collective mismatch: rank 0 val broadcast vs other ranks in backward
   Fix: dist.barrier() after val_tensor.tolist()

10. Deprecated GradScaler
    Fix: torch.amp.GradScaler('cuda')

## NEXT STEPS (in order)
1. Run extract.py on current best checkpoint (fold 1)
2. Test representations with LogisticRegression — may already beat baseline
3. Retrain with stronger regularisation config (above) for all 5 folds
4. Process other flanks: edit pt_file in config.py, rerun create_transformer_dataset.py
5. Repeat training + extraction for flanks 128, 256, 512
6. Compare: transformer reps vs mean-pooling reps → same LR classifier
7. Compare AUC across flanks (transformer should show same 128<256<512<1024 trend)
8. UMAP of representations coloured by ASD/control
9. Verify multi-GPU ep9 fix with short test run (epochs=15, n_folds=1)
10. Optional: ablate positional encoding (zero pos_embedding → does AUC drop?)
11. Optional: RoPE instead of learnable positional encoding

## PI DISCUSSION POINTS
- Baseline already shows biology: longer DNA context = better AUC (128→1024)
- Transformer at 0.625 vs mean-pool at 0.666 — gap expected, not a failure
- End-to-end AUC ≠ representation quality — need extract.py + LR comparison
- ASD is highly polygenic; even 0.65-0.68 AUC from variants alone is notable
- Key experiment: transformer reps + LR vs mean-pool reps + LR (same classifier)
- PR-AUC may be more informative than ROC-AUC given class imbalance (41/59)
- Attention weights = potential interpretability (which variants model focused on)

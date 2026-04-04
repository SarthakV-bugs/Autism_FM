# SPARK DAFT — Variant Transformer Project Memory
# ================================================
# Use this to resume context in a new Claude conversation.
# Paste this entire file and say "resume from project memory".

## PROJECT OVERVIEW
Building a Transformer-based aggregator on SPARK ASD genomic data.
Goal: learn sample-level representations from per-variant NT embeddings
for ASD vs control classification, with long-term goal of a foundation
model for autism genomics.

### Conceptual pipeline
NT embeddings (frozen, per variant, 1280-dim)
    ↓
create_transformer_dataset.py  →  processed_embeddings_1024.pt
    ↓
train.py (Transformer aggregator, CLS token)
    ↓
extract.py  →  sample_transformer_Aggr_1024.h5  (4935 × 1280)
    ↓
Downstream: LogisticRegression, UMAP, flank comparison, PCA diagnostics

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
- Flanks: 128, 256, 512, 1024 bp (all four processed and available)

### Mappings
- Path: aligned_5k_mappings.pkl
- Keys: master_ids, mappings (dict per flank), flank_files, dataset_keys, variant_counts

### Processed datasets (all available)
- processed_embeddings_128.pt
- processed_embeddings_256.pt
- processed_embeddings_512.pt
- processed_embeddings_1024.pt   ← primary, used for all training runs
- Format: list of 5000 dicts:
    embeddings  : float32 [1200, 1280]  MAX_LEN=1200, zero-padded
    mask        : bool    [1200]        True=real, False=padding
    sample_id   : str
    num_variants: int
- Size  : ~29GB (1024 flank)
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
└── data_loading.py                # DDP-safe staggered loader (moved out of utils/)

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

## TRAINING DETAILS

### Multi-GPU DDP (RECOMMENDED — now confirmed working)
cd /mnt/data/shyam/sarthak/SPARK_DAFT/transformer_aggregation
torchrun --nproc_per_node=4 --master_port=29501 train.py

### Single GPU (fallback)
python train.py --no_ddp

### Timing (4-GPU DDP, batch=32 per GPU = 128 effective)
~50 seconds per epoch, ~40 min per fold, ~3.5 hours for full 5-fold run

### Key training implementation details
- Scheduler    : linear warmup → CosineAnnealingLR, eta_min=1e-6
- Loss         : CrossEntropyLoss + inverse-freq class weights + label_smoothing=0.1
- Val          : rank 0 only evaluates, results broadcast to all ranks
- drop_last    : True on train loader (even batches across ranks)
- GradScaler   : torch.amp.GradScaler('cuda') (not deprecated version)
- Logging      : transformer_runs/train_TIMESTAMP.log
- n_folds=1    : uses train_test_split(test_size=0.2) instead of StratifiedKFold
                 (StratifiedKFold requires n_splits ≥ 2)

### Critical DDP bugs fixed (all confirmed resolved)
1.  np.argsort on tuples → 2D index → emb shape (708,2,1280)
    Fix: np.lexsort((pos_ints, chrom_ints))
2.  DDP: 4 processes read 29GB simultaneously → I/O crash
    Fix: staggered load with page cache
3.  share_memory_() per tensor → Too many open files
    Fix: stack into 2 big tensors, share those (2 fd's)
4.  torchrun from wrong directory → train.py not found
    Fix: cd into transformer_aggregation/ first
5.  NCCL timeout at ep 8
    Fix: timedelta(minutes=120)
6.  Val DistributedSampler uneven split → NCCL hang
    Fix: rank 0 eval only + dist.broadcast()
7.  int64 overflow in DDP param verify
    Fix: train_idx.tolist(), val_idx.tolist()
8.  DataLoader worker exhaustion at ep 9
    Fix: persistent_workers=True
9.  CRITICAL — early stopping hang at ep 9 (root cause identified and fixed):
    Bug: `if val_auc > best_val_auc and is_main()` — non-main ranks always
    incremented patience_ctr and broke out of loop after patience=8 epochs,
    while rank 0 was still in backward pass → NCCL deadlock every run.
    Fix: broadcast `improved` boolean from rank 0 to all ranks before
    any break/continue decision. All ranks now make identical loop decisions.
10. Deprecated GradScaler
    Fix: torch.amp.GradScaler('cuda')
11. Port conflict on 29500
    Fix: torchrun --master_port=29501 (or 29502, 29503 if still occupied)
12. n_folds=1 crash (StratifiedKFold requires ≥2)
    Fix: conditional split — if n_folds==1 use train_test_split, else StratifiedKFold
13. device_id warning in init_process_group
    Fix: device_id=torch.device(f'cuda:{int(os.environ["LOCAL_RANK"])}')

## RESULTS

### Mean-pooling baseline (flank comparison)
Flank  Accuracy       ROC-AUC        F1             PR-AUC
128    0.607±0.013    0.642±0.014    0.547±0.024    0.538
256    0.602±0.008    0.635±0.017    0.543±0.010    0.546
512    0.617±0.014    0.659±0.018    0.561±0.020    0.556
1024   0.619±0.012    0.666±0.014    0.562±0.022    0.563
→ Longer flanks consistently better (biological signal in DNA context)
→ 1024 bp is best flank

### Transformer + LR classifier (CLS reps from best fold 1 checkpoint)
AUC: 0.628 ± 0.014   (below mean-pooling baseline)
Permutation AUC: ~0.50 → signal is real, not noise

### Transformer end-to-end training results

Run 1 (dropout=0.3, lr=3e-5, wd=1e-4, epochs=40, single GPU, batch=128)
  Fold 1-5 AUC: 0.6360 / 0.6058 / 0.6363 / 0.6205 / 0.6267
  Mean AUC: 0.6251 ± 0.0113

Run 2 (dropout=0.5, lr=3e-5, wd=5e-4, epochs=60, 4-GPU DDP, batch=32/GPU)
  Fold 1-5 AUC: 0.6419 / 0.6584 / 0.6684 / 0.6501 / 0.6160
  Mean AUC: 0.6470 ± 0.0178   ← best run, fold 3 already beats mean-pooling

### Summary comparison
Mean-pooling 1024:       0.666 ± 0.014   ← baseline
Transformer run 1:       0.625 ± 0.011
Transformer run 2:       0.647 ± 0.018   ← best, gap narrowing
Transformer + LR (CLS):  0.628 ± 0.014

## DIAGNOSTIC FINDINGS (CRITICAL)

### False positive confidence analysis
- ~98-100% of false positives have prediction probability above the median
- Model is confidently wrong, not uncertain
- This pattern is identical across mean-pooling and transformer aggregation
- Conclusion: the issue is not aggregation — it is the embedding space

### PCA analysis (breakthrough finding)
PCA of mean-pooled sample embeddings reveals TWO DISTINCT STRUCTURES:

Structure 1 — Right blob (PC1: 0 to +3)
  - ~4700+ samples
  - Dense, circular
  - Mixed ASD and control
  - Main cohort

Structure 2 — Left diagonal line (PC1: -5 to -12)
  - ~200 samples
  - Perfect linear pattern (NOT a biological cluster)
  - Almost entirely false positives
  - Geometrically structured → technical artifact, not biology

A perfect diagonal line in PCA = samples varying along exactly one axis =
likely a batch effect, ancestry outlier group, or related individuals
(SPARK is a family cohort — probands may share variants by descent).

### Root cause hypothesis
The diagonal cluster samples are likely one of:
  a) Samples from a different sequencing batch/platform
  b) A highly homogeneous ancestry subgroup (founder population)
  c) Related individuals (probands sharing haplotypes by descent)
The model learns "diagonal cluster → ASD" and confidently misclassifies
controls from that cluster as ASD.

### UMAP confirmation
Multi-modal structure confirmed. Diagonal pattern persists in UMAP.
No cluster shows clean ASD/control separation.

### Core conclusion
The classification ceiling (~0.666 AUC) is NOT caused by:
  - Aggregation strategy (mean vs transformer — both hit same ceiling)
  - Classifier choice (LR is sufficient)
It IS caused by:
  - Embedding space multimodality driven by technical/population confounders
  - NT embeddings not fine-tuned for ASD classification task
  - No variant-impact signal in embedding norms (all variants ~same magnitude)

## CURRENT CONFIG (run 2, best so far)
CONFIG = {
    'embed_dim'      : 1280,
    'num_layers'     : 2,
    'num_heads'      : 8,
    'dim_feedforward': 2560,
    'dropout'        : 0.5,
    'max_len'        : 1200,
    'epochs'         : 60,
    'batch_size'     : 32,        # per GPU; 128 effective with 4 GPUs
    'lr'             : 3e-5,
    'weight_decay'   : 5e-4,
    'grad_clip'      : 1.0,
    'warmup_epochs'  : 5,
    'n_folds'        : 5,
    'seed'           : 42,
    # patience = 12 hardcoded in train.py — move to CONFIG
}

## NEXT STEPS (in order of priority)

### Immediate — diagnose the diagonal cluster
1. Extract sample IDs where PC1 < -4
2. Check their family_sf_id, relationship, proband status in registration CSV
3. Check variant counts — do these samples have unusually many/few variants?
4. Retrain base_classifier.py excluding diagonal cluster → does AUC change?

### Short term — improve signal
5. Add variant-level features alongside NT embeddings:
   - CADD score (variant pathogenicity)
   - SFARI gene score (ASD-specific prior)
   - De novo status if trio data available
   These give the model explicit impact signal that NT embeddings lack.

6. Multi-scale flank fusion — combine 128/256/512/1024 embeddings per variant:
   variant_emb = Σ_f w_f × e_f  (learned scalar per flank)
   Requires changes to create_transformer_dataset.py and dataset.py.
   Scientifically motivated: different variant types need different context.

### Medium term — architecture shift (novelty)
7. Implement attention-based MIL (Ilse et al. 2018):
   a_k = softmax(w · tanh(V · h_k))
   z   = Σ_k a_k · h_k
   Produces per-variant importance scores — interpretability built in.
   Direct scientific output: which variants the model attends to.

8. Hierarchical aggregation (most novel for genomics):
   Level 1: variants → gene (group by gene, attention pool)
   Level 2: genes → sample (attention pool over gene embeddings)
   Biologically motivated — ASD is gene-level, not variant-level.
   Analog of HIPT (Chen et al. 2021) for histopathology.

9. SFARI prior injection into gene-level attention:
   attn_logits += learned_scalar × sfari_score[gene]
   Combines domain knowledge with learned attention.

### Long term — foundation model direction
10. Contrastive pre-training on all SPARK variants (not just ASD/control)
11. Masked variant modeling (reconstruct masked NT embeddings from context)

## KEY PAPERS TO READ (priority order)
1. Ilse et al. 2018 — Attention-based Deep MIL (ICML)              ← read first
2. Clarke et al. 2024 — DeepRVAT (Nature Genetics)                 ← direct competitor
3. Lee et al. 2019 — Set Transformer (ICML)                        ← better CLS
4. Chen et al. 2021 — HIPT (NeurIPS)                               ← hierarchical blueprint
5. Satterstrom et al. 2020 — ASD exome sequencing (Cell)           ← biology
6. Dalla-Torre et al. 2023 — Nucleotide Transformer (Nature Methods) ← our embeddings
7. Chen et al. 2020 — SimCLR                                       ← pre-training

## PI DISCUSSION POINTS
- Baseline shows real biology: longer DNA context = better AUC (128→1024)
- High-confidence FPs indicate confounding structure, not model failure
- Diagonal cluster in PCA = likely batch/ancestry effect — needs investigation
- Transformer at 0.647 vs mean-pool at 0.666 — gap closing, fold 3 already beats baseline
- ASD is highly polygenic; 0.65-0.68 AUC from variants alone is notable
- Key next experiment: hierarchical MIL with SFARI prior vs flat aggregation
- Attention weights = interpretability — which variants/genes drive prediction
- Story for paper: "NT embeddings + hierarchical biological aggregation +
  domain-informed attention outperforms flat aggregation and produces
  interpretable gene-level importance scores consistent with known ASD biology"

"""
train_hier_adv.py — Adversarially deconfounded + ancestry-stratified CV training.

Two key upgrades over train_hier.py:

  1. ADVERSARIAL DECONFOUNDING
     ─────────────────────────
     The encoder is penalised for encoding PC1 (ancestry proxy) via a
     Gradient Reversal Layer + adversarial head.

     Total loss = L_cls  +  lambda_adv * L_adv
       L_cls = CrossEntropy(logits, label)
       L_adv = MSE(adv_pred, pc1_score)   (gradient reversed into encoder)

     lambda_adv is annealed from 0 → max_lambda_adv using the DANN schedule:
       lambda(p) = 2 / (1 + exp(-10 * p))  - 1,   p = epoch / total_epochs
     This prevents the adversarial signal from destabilising early training.

  2. ANCESTRY-STRATIFIED CROSS-VALIDATION
     ──────────────────────────────────────
     Instead of stratifying only on ASD/control label, each sample is assigned
     a combined strata key:  label * n_bins + pc1_bin
     This ensures every fold has a matched distribution of BOTH diagnosis AND
     ancestry (PC1) — preventing ancestry leakage across folds.

     PC1 scores are loaded from a CSV produced by your PCA analysis script:
       --pc1_csv  /path/to/pc1_coords.csv   (columns: sample_id, PC1)

  3. DDP SUPPORT (unchanged from train_hier.py)

Launch:
  # Single GPU
  python train_hier_adv.py --no_ddp

  # Multi-GPU DDP
  torchrun --nproc_per_node=4 train_hier_adv.py

  # Key flags
  python train_hier_adv.py --no_ddp \
      --pc1_csv  /path/to/pca_coords.csv \
      --max_lambda_adv 1.0 \
      --n_pc1_bins 5
"""

import os
import sys
import logging
import argparse
import traceback
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from tqdm import tqdm

from config import CONFIG
from dataset_hier import HierVariantDataset, collate_fn, load_label_map
from model_hier_adv import HierarchicalTransformerAdv


# ═══════════════════════════════════════════════════════════════════════════════
#  Logging
# ═══════════════════════════════════════════════════════════════════════════════

def setup_logger(output_dir, rank):
    if rank != 0:
        logging.basicConfig(level=logging.ERROR)
        return None
    os.makedirs(output_dir, exist_ok=True)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(output_dir, f"train_hier_adv_{ts}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_path, mode="w"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    def _exc_hook(t, v, tb):
        if issubclass(t, KeyboardInterrupt):
            sys.__excepthook__(t, v, tb); return
        logging.critical("Uncaught exception:\n" +
                         "".join(traceback.format_exception(t, v, tb)))
    sys.excepthook = _exc_hook
    logging.info(f"Log: {log_path}")
    return log_path

def log(msg, level="info"):
    if is_main():
        getattr(logging, level)(msg)


# ═══════════════════════════════════════════════════════════════════════════════
#  Utilities
# ═══════════════════════════════════════════════════════════════════════════════

def is_main():
    return (not dist.is_available()) or \
           (not dist.is_initialized()) or \
           (dist.get_rank() == 0)

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_class_weights(label_list, device):
    counts  = torch.bincount(torch.tensor(label_list))
    weights = 1.0 / counts.float()
    weights = weights / weights.sum() * len(counts)
    return weights.to(device)

def warmup_lambda(epoch, warmup_epochs):
    return (epoch + 1) / warmup_epochs if epoch < warmup_epochs else 1.0

def dann_lambda(epoch, total_epochs, max_lambda):
    """
    DANN annealing schedule.
    Ramps smoothly from ~0 at epoch 0 to max_lambda at epoch total_epochs.
    Prevents adversarial destabilisation during early learning.
    """
    p   = epoch / max(total_epochs, 1)
    lam = 2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0   # sigmoid-like ramp in [0, 1]
    return float(lam * max_lambda)

def n_genes_from_state_dict(state_dict):
    key = "gene_embed.weight"
    if key not in state_dict:
        raise KeyError(f"\'{key}\' not found — is this a hierarchical checkpoint?")
    return state_dict[key].shape[0] - 1


# ═══════════════════════════════════════════════════════════════════════════════
#  PC1 loading + ancestry-stratified split
# ═══════════════════════════════════════════════════════════════════════════════

def load_pc1_scores(csv_path: str, sample_ids: list) -> np.ndarray:
    """
    Load PC1 scores from the PCA analysis output CSV.
    Expected columns: sample_id  (or subject_sp_id),  PC1

    Returns a float32 array aligned to sample_ids order.
    Missing samples get PC1=0.0 with a warning.
    """
    df  = pd.read_csv(csv_path)
    id_col = "sample_id" if "sample_id" in df.columns else df.columns[0]
    pc_col = "PC1"       if "PC1"       in df.columns else df.columns[1]

    df[id_col] = df[id_col].astype(str).str.strip()
    pc1_map    = dict(zip(df[id_col], df[pc_col].astype(float)))

    scores  = []
    missing = 0
    for sid in sample_ids:
        if sid in pc1_map:
            scores.append(pc1_map[sid])
        else:
            scores.append(0.0)
            missing += 1

    if missing:
        log(f"[PC1] WARNING: {missing}/{len(sample_ids)} samples missing from "
            f"{csv_path} — using PC1=0.0 for those samples.")
    log(f"[PC1] Loaded {len(scores)-missing} PC1 scores from {csv_path}")
    return np.array(scores, dtype=np.float32)


def ancestry_stratified_splits(labels, pc1_scores, n_folds, n_pc1_bins, seed):
    """
    Stratify by BOTH diagnosis label AND ancestry (PC1 bin).

    Combined strata key = label * n_pc1_bins + pc1_bin
    This guarantees every fold has a matched ASD/control AND PC1 distribution.

    Returns list of (train_idx, val_idx) tuples — same API as StratifiedKFold.
    """
    labels     = np.array(labels)
    # Bin PC1 into n_pc1_bins quantile-based bins
    bins       = pd.qcut(pc1_scores, q=n_pc1_bins, labels=False,
                          duplicates="drop").astype(int)
    n_actual_bins = int(bins.max()) + 1

    strata = labels * n_actual_bins + bins

    log(f"[Strata] Using {n_actual_bins} PC1 bins × 2 labels "
        f"= {n_actual_bins*2} combined strata")
    log(f"  PC1 bin counts: {np.bincount(bins)}")

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(np.arange(len(labels)), strata))


# ═══════════════════════════════════════════════════════════════════════════════
#  Training and eval loops
# ═══════════════════════════════════════════════════════════════════════════════

def train_epoch_adv(model, loader, optimizer, criterion, scaler,
                    device, grad_clip, epoch, total_epochs,
                    max_lambda_adv, pc1_map, warmup_epochs):
    """
    One adversarial training epoch.
    lambda_adv is annealed per epoch via DANN schedule.
    pc1_map : dict sample_id → float  (PC1 score, normalised)
    """
    model.train()
    total_loss = total_cls = total_adv = 0.0
    all_labels, all_probs = [], []

    lam = dann_lambda(epoch - 1, total_epochs, max_lambda_adv)
    model_core = model.module if hasattr(model, "module") else model
    model_core.set_adv_lambda(lam)

    pbar = tqdm(loader, desc=f" Ep {epoch:3d} Train [λ={lam:.3f}]",
                disable=not is_main(), dynamic_ncols=True,
                leave=False, file=sys.stdout)

    for batch in pbar:
        emb      = batch["embeddings"].to(device, non_blocking=True)
        mask     = batch["mask"].to(device, non_blocking=True)
        gene_ids = batch["gene_ids"].to(device, non_blocking=True)
        labels   = batch["label"].to(device, non_blocking=True)

        # Build PC1 target for this batch
        pc1_targets = torch.tensor(
            [pc1_map.get(sid, 0.0) for sid in batch["sample_id"]],
            dtype=torch.float32, device=device
        )

        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out      = model(emb, mask, gene_ids)            # forward_adv via __call__
            l_cls    = criterion(out["logits"], labels)
            l_adv    = nn.functional.mse_loss(out["adv_pred"], pc1_targets)
            loss     = l_cls + lam * l_adv

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        total_cls  += l_cls.item()
        total_adv  += l_adv.item()

        probs = torch.softmax(out["logits"].detach().float(), dim=-1)[:, 1]
        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        pbar.set_postfix({"cls": f"{l_cls.item():.3f}",
                          "adv": f"{l_adv.item():.3f}"})

    n    = len(loader)
    auc  = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0
    return total_loss/n, total_cls/n, total_adv/n, auc, lam


@torch.no_grad()
def eval_epoch(model, loader, criterion, device, epoch):
    model.eval()
    total_loss = 0.0
    all_labels, all_probs, all_preds = [], [], []

    pbar = tqdm(loader, desc=f" Ep {epoch:3d} Val ",
                disable=not is_main(), dynamic_ncols=True,
                leave=False, file=sys.stdout)

    for batch in pbar:
        emb      = batch["embeddings"].to(device, non_blocking=True)
        mask     = batch["mask"].to(device, non_blocking=True)
        gene_ids = batch["gene_ids"].to(device, non_blocking=True)
        labels   = batch["label"].to(device, non_blocking=True)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out  = model(emb, mask, gene_ids)
            loss = criterion(out["logits"], labels)

        total_loss += loss.item()
        probs  = torch.softmax(out["logits"].float(), dim=-1)[:, 1]
        preds  = out["logits"].float().argmax(dim=-1)
        all_probs.extend(probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0
    acc = accuracy_score(all_labels, all_preds)
    return total_loss / len(loader), auc, acc


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Adversarial + ancestry-stratified hierarchical transformer training"
    )
    parser.add_argument("--no_ddp",         action="store_true")
    parser.add_argument("--pc1_csv",        default=None,
                        help="CSV with columns [sample_id, PC1]. "
                             "If omitted, ancestry stratification is skipped "
                             "and adversarial loss is disabled.")
    parser.add_argument("--max_lambda_adv", type=float, default=1.0,
                        help="Maximum adversarial lambda (default 1.0). "
                             "Try 0.1, 0.5, 1.0. Higher = stronger deconfounding.")
    parser.add_argument("--n_pc1_bins",     type=int, default=5,
                        help="Number of PC1 quantile bins for stratified CV (default 5)")
    args = parser.parse_args()

    use_adv = args.pc1_csv is not None
    if not use_adv:
        log("WARNING: --pc1_csv not provided. Running without adversarial loss "
            "or ancestry stratification (same as standard training).")

    # ── DDP setup ──────────────────────────────────────────────────────────────
    use_ddp = not args.no_ddp and torch.cuda.device_count() > 1
    if use_ddp:
        dist.init_process_group(
            backend="nccl",
            timeout=timedelta(minutes=120),
            device_id=torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}"),
        )
        local_rank = int(os.environ["LOCAL_RANK"])
        device     = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device     = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        local_rank = 0

    log_path = setup_logger(CONFIG["output_dir"], local_rank)
    set_seed(CONFIG["seed"])
    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    try:
        # ── Load data ───────────────────────────────────────────────────────────
        log("Loading hierarchical dataset...")
        pt_file   = CONFIG["processed_pt"]
        data_blob = torch.load(pt_file, weights_only=False)
        samples   = data_blob["samples"] if isinstance(data_blob, dict) else data_blob
        n_genes   = data_blob.get("n_genes", None) if isinstance(data_blob, dict) else None

        label_map    = load_label_map(CONFIG["labels_csv"])
        full_dataset = HierVariantDataset(samples, label_map, soft_risk_map=None)
        all_labels   = [full_dataset[i]["label"].item() for i in range(len(full_dataset))]
        all_ids      = [full_dataset[i]["sample_id"]    for i in range(len(full_dataset))]

        log(f"Dataset: {len(full_dataset)} samples "
            f"(ASD={sum(all_labels)}, ctrl={len(all_labels)-sum(all_labels)})")

        # Infer n_genes if not stored in blob
        if n_genes is None:
            all_gids = torch.cat([s["gene_ids"].view(-1) for s in samples])
            n_genes  = int(all_gids[all_gids >= 0].max().item())
            log(f"Inferred n_genes={n_genes} from data")
        else:
            log(f"n_genes={n_genes} (from processed .pt)")

        # ── Load PC1 scores ─────────────────────────────────────────────────────
        if use_adv:
            pc1_scores = load_pc1_scores(args.pc1_csv, all_ids)
            # Normalise to zero-mean unit-variance for stable MSE training
            pc1_mean   = pc1_scores.mean()
            pc1_std    = pc1_scores.std() + 1e-8
            pc1_norm   = (pc1_scores - pc1_mean) / pc1_std
            pc1_map    = dict(zip(all_ids, pc1_norm.tolist()))
            log(f"[PC1] Normalised: mean={pc1_mean:.3f}  std={pc1_std:.3f}")
        else:
            pc1_scores = np.zeros(len(full_dataset))
            pc1_map    = {}

        # ── Config summary ──────────────────────────────────────────────────────
        log("=" * 60)
        log("ADVERSARIAL TRAINING CONFIG")
        log(f"  use_adv        : {use_adv}")
        log(f"  max_lambda_adv : {args.max_lambda_adv}")
        log(f"  n_pc1_bins     : {args.n_pc1_bins}")
        for k, v in CONFIG.items():
            log(f"  {k:<20}: {v}")
        log("=" * 60)

        # ── Build CV splits ─────────────────────────────────────────────────────
        indices = np.arange(len(full_dataset))

        if CONFIG["n_folds"] == 1:
            train_idx, val_idx = train_test_split(
                indices, test_size=0.2,
                stratify=all_labels, random_state=CONFIG["seed"]
            )
            fold_splits = [(train_idx, val_idx)]
        elif use_adv:
            log("[CV] Using ancestry-stratified CV (label × PC1 bin)")
            fold_splits = ancestry_stratified_splits(
                all_labels, pc1_scores,
                n_folds=CONFIG["n_folds"],
                n_pc1_bins=args.n_pc1_bins,
                seed=CONFIG["seed"],
            )
        else:
            log("[CV] Using standard StratifiedKFold (label only)")
            skf         = StratifiedKFold(n_splits=CONFIG["n_folds"],
                                          shuffle=True, random_state=CONFIG["seed"])
            fold_splits = list(skf.split(indices, all_labels))

        # ── 5-Fold training ─────────────────────────────────────────────────────
        fold_results = []

        for fold, (train_idx, val_idx) in enumerate(fold_splits):
            log(f"\n{'='*60}")
            log(f"FOLD {fold+1}/{len(fold_splits)} "
                f"(train={len(train_idx)}, val={len(val_idx)})")

            # Sanity: check PC1 balance across splits
            if use_adv:
                train_pc1 = pc1_scores[train_idx]
                val_pc1   = pc1_scores[val_idx]
                log(f"  PC1 train mean={train_pc1.mean():.2f} ± {train_pc1.std():.2f} | "
                    f"val mean={val_pc1.mean():.2f} ± {val_pc1.std():.2f}")
            log("="*60)

            train_ds = Subset(full_dataset, train_idx.tolist())
            val_ds   = Subset(full_dataset, val_idx.tolist())

            train_labels  = [all_labels[i] for i in train_idx]
            class_weights = get_class_weights(train_labels, device)

            train_sampler = DistributedSampler(train_ds, shuffle=True) if use_ddp else None
            train_loader  = DataLoader(
                train_ds, batch_size=CONFIG["batch_size"],
                sampler=train_sampler, shuffle=(train_sampler is None),
                num_workers=4, pin_memory=True, collate_fn=collate_fn, drop_last=True,
            )
            val_loader = DataLoader(
                val_ds, batch_size=CONFIG["batch_size"] * 2,
                shuffle=False, num_workers=4, pin_memory=True,
                collate_fn=collate_fn, drop_last=False,
            )

            # Fresh model each fold
            model = HierarchicalTransformerAdv(CONFIG, n_genes=n_genes).to(device)
            if use_ddp:
                model = DDP(model, device_ids=[local_rank], find_unused_parameters=True) #Reset to false later - 10 april

            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            log(f"Model parameters: {n_params:,}")

            criterion     = nn.CrossEntropyLoss(weight=class_weights)
            optimizer     = torch.optim.AdamW(
                model.parameters(), lr=CONFIG["lr"],
                weight_decay=CONFIG["weight_decay"],
            )
            warmup_sched  = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lr_lambda=lambda ep: warmup_lambda(ep, CONFIG["warmup_epochs"]),
            )
            cosine_sched  = CosineAnnealingLR(
                optimizer,
                T_max=CONFIG["epochs"] - CONFIG["warmup_epochs"],
                eta_min=1e-6,
            )
            scaler        = torch.amp.GradScaler("cuda")

            best_val_auc  = 0.0
            patience_ctr  = 0
            patience      = CONFIG.get("patience", 20) #was 15 for run 2
            best_ckpt     = os.path.join(
                CONFIG["output_dir"],
                f"hier_adv_best_fold_{fold+1}.pt"
            )

            for epoch in range(1, CONFIG["epochs"] + 1):
                if use_ddp and train_sampler is not None:
                    train_sampler.set_epoch(epoch)

                train_loss, cls_loss, adv_loss, train_auc, lam = train_epoch_adv(
                    model, train_loader, optimizer, criterion, scaler,
                    device, CONFIG["grad_clip"], epoch, CONFIG["epochs"],
                    args.max_lambda_adv if use_adv else 0.0,
                    pc1_map, CONFIG["warmup_epochs"],
                )

                if is_main():
                    val_loss, val_auc, val_acc = eval_epoch(
                        model, val_loader, criterion, device, epoch
                    )
                else:
                    val_loss = val_auc = val_acc = 0.0

                if use_ddp:
                    t = torch.tensor([val_loss, val_auc, val_acc], device=device)
                    dist.broadcast(t, src=0)
                    val_loss, val_auc, val_acc = t.tolist()

                if epoch <= CONFIG["warmup_epochs"]:
                    warmup_sched.step()
                else:
                    cosine_sched.step()

                lr_now = optimizer.param_groups[0]["lr"]
                log(
                    f"Ep {epoch:3d} | lr {lr_now:.2e} | λ_adv {lam:.3f} | "
                    f"cls {cls_loss:.4f}  adv {adv_loss:.4f} | "
                    f"train_auc {train_auc:.4f} | "
                    f"val_auc {val_auc:.4f}  val_acc {val_acc:.4f}"
                )

                improved = (val_auc > best_val_auc) if is_main() else False
                if use_ddp:
                    imp = torch.tensor([float(improved)], device=device)
                    dist.broadcast(imp, src=0)
                    improved = imp.item() > 0.5

                if improved:
                    best_val_auc = val_auc
                    patience_ctr = 0
                    if is_main():
                        state = model.module.state_dict() if use_ddp else model.state_dict()
                        torch.save({
                            "epoch":      epoch,
                            "state_dict": state,
                            "val_auc":    val_auc,
                            "config":     CONFIG,
                            "arch":       "hier_adv",
                            "n_genes":    n_genes,
                        }, best_ckpt)
                        log(f" ✓ Checkpoint saved (val_auc={val_auc:.4f}) → {best_ckpt}")
                else:
                    patience_ctr += 1
                    if patience_ctr >= patience:
                        log(f" Early stopping at epoch {epoch}")
                        break

            log(f"\nFold {fold+1} best val AUC: {best_val_auc:.4f}")
            fold_results.append(best_val_auc)

        log(f"\n{'='*60}")
        log(f"CV Results : {[f'{x:.4f}' for x in fold_results]}")
        log(f"Mean AUC   : {np.mean(fold_results):.4f} ± {np.std(fold_results):.4f}")
        log(f"{'='*60}")

    except Exception:
        logging.critical(f"Fatal error:\n{traceback.format_exc()}")
        raise
    finally:
        if use_ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

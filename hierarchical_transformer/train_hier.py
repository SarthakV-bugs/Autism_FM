"""
Hierarchical Variant Transformer - Training (single GPU or DDP-style scaffold)

This is a near-clone of your original train-7.py, adapted for:
- HierarchicalVariantDataset (embeddings + mask + gene_ids + optional soft_risk)
- HierarchicalTransformer model with multi-task heads (logits + soft_pred)
"""

import os
import sys
import logging
import argparse
import traceback
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from datetime import datetime, timedelta
from tqdm import tqdm

from config import CONFIG
from dataset_hier import (
    HierVariantDataset,
    collate_fn,
    load_label_map,
    load_soft_risk_map,
)
from model_hier import HierarchicalTransformer
from data_loading import load_samples_ddp  # reuse your existing loader


# ─────────────────────────── Logging ───────────────────────────

def setup_logger(output_dir, rank):
    if rank != 0:
        logging.basicConfig(level=logging.ERROR)
        return None

    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(output_dir, f'train_hier_{timestamp}.log')

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(log_path, mode='w'),
            logging.StreamHandler(sys.stdout),
        ],
    )

    def handle_exception(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        logging.critical(
            "Uncaught exception:\n" +
            "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        )

    sys.excepthook = handle_exception

    logging.info(f"Log file: {log_path}")
    return log_path


def is_main():
    return (not dist.is_available()) or (not dist.is_initialized()) or (dist.get_rank() == 0)


def log(msg, level='info'):
    if is_main():
        getattr(logging, level)(msg)


# ─────────────────────────── Utilities ───────────────────────────

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_class_weights(label_list, device):
    counts = torch.bincount(torch.tensor(label_list))
    weights = 1.0 / counts.float()
    weights = weights / weights.sum() * len(counts)
    return weights.to(device)


def warmup_lambda(epoch, warmup_epochs):
    if epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    return 1.0


def compute_loss(outputs, labels, batch, ce_criterion, cfg, device):
    """
    Combine CE (ASD) + optional MSE (soft-risk) just like we discussed.
    """
    ce = ce_criterion(outputs["logits"], labels)
    total = ce
    mse_value = 0.0

    if "soft_risk" in batch:
        soft_target = batch["soft_risk"].to(device, non_blocking=True)
        mse = nn.functional.mse_loss(outputs["soft_pred"], soft_target)
        total = total + cfg["soft_risk_weight"] * mse
        mse_value = float(mse.item())

    return total, float(ce.item()), mse_value


# ─────────────────────────── Train / Eval ───────────────────────────

def train_epoch(model, loader, optimizer, ce_criterion, scaler, device, grad_clip, epoch, cfg):
    model.train()
    total_loss = 0.0
    total_ce = 0.0
    total_mse = 0.0
    all_labels, all_probs = [], []

    pbar = tqdm(
        loader,
        desc=f" Ep {epoch:3d} Train",
        disable=not is_main(),
        dynamic_ncols=True,
        leave=False,
        file=sys.stdout,
    )

    for batch in pbar:
        emb = batch['embeddings'].to(device, non_blocking=True)
        mask = batch['mask'].to(device, non_blocking=True)
        gene_ids = batch['gene_ids'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            outputs = model(emb, mask, gene_ids)
            loss, ce_val, mse_val = compute_loss(outputs, labels, batch, ce_criterion, cfg, device)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        total_ce += ce_val
        total_mse += mse_val

        probs = torch.softmax(outputs["logits"].detach().float(), dim=-1)[:, 1]
        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss = total_loss / len(loader)
    avg_ce = total_ce / len(loader)
    avg_mse = total_mse / len(loader)
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0
    return avg_loss, avg_ce, avg_mse, auc


@torch.no_grad()
def eval_epoch(model, loader, ce_criterion, device, epoch, cfg):
    model.eval()
    total_loss = 0.0
    total_ce = 0.0
    total_mse = 0.0
    all_labels, all_probs, all_preds = [], [], []

    pbar = tqdm(
        loader,
        desc=f" Ep {epoch:3d} Val ",
        disable=not is_main(),
        dynamic_ncols=True,
        leave=False,
        file=sys.stdout,
    )

    for batch in pbar:
        emb = batch['embeddings'].to(device, non_blocking=True)
        mask = batch['mask'].to(device, non_blocking=True)
        gene_ids = batch['gene_ids'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            outputs = model(emb, mask, gene_ids)
            loss, ce_val, mse_val = compute_loss(outputs, labels, batch, ce_criterion, cfg, device)

        total_loss += loss.item()
        total_ce += ce_val
        total_mse += mse_val

        probs = torch.softmax(outputs["logits"].float(), dim=-1)[:, 1]
        preds = outputs["logits"].float().argmax(dim=-1)
        all_probs.extend(probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    avg_ce = total_ce / len(loader)
    avg_mse = total_mse / len(loader)
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, avg_ce, avg_mse, auc, acc


# ─────────────────────────── Main ───────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no_ddp', action='store_true', help='Single GPU mode')
    args = parser.parse_args()

    cfg = CONFIG

    # ── DDP setup ──
    use_ddp = not args.no_ddp and torch.cuda.device_count() > 1
    if use_ddp:
        local_rank = int(os.environ['LOCAL_RANK'])
        dist.init_process_group(
            backend='nccl',
            timeout=timedelta(minutes=120),
            device_id=torch.device(f'cuda:{local_rank}'),
        )
        device = torch.device(f'cuda:{local_rank}')
        torch.cuda.set_device(device)
    else:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        local_rank = 0

    log_path = setup_logger(cfg['output_dir'], local_rank)
    set_seed(cfg['seed'])
    os.makedirs(cfg['output_dir'], exist_ok=True)

    try:
        # ── Load hierarchical data (.pt saved by prepare_hierarchical_data.py) ──
        log("Loading hierarchical samples...")
        hier_data = load_samples_ddp(cfg['processed_pt'], local_rank, use_ddp)
        samples = hier_data["samples"]
        gene_vocab = hier_data["gene_vocab"]
        n_genes = len(gene_vocab)
        log(f"Loaded {len(samples)} samples, n_genes={n_genes}")

        label_map = load_label_map(cfg['labels_csv'])
        soft_risk_map = load_soft_risk_map(cfg['soft_risk_csv'])

        full_dataset = HierVariantDataset(samples, label_map, soft_risk_map=soft_risk_map)
        all_labels = [full_dataset[i]['label'].item() for i in range(len(full_dataset))]
        log(f"Final dataset: {len(full_dataset)} samples "
            f"(ASD={sum(all_labels)}, control={len(all_labels)-sum(all_labels)})")

        # ── Config summary ──
        log("=" * 60)
        log("CONFIG SUMMARY")
        for k, v in cfg.items():
            log(f" {k:20s}: {v}")
        log("=" * 60)

        # ── CV splits ──
        indices = np.arange(len(full_dataset))
        fold_results = []

        if cfg['n_folds'] == 1:
            train_idx, val_idx = train_test_split(
                indices,
                test_size=0.2,
                stratify=all_labels,
                random_state=cfg['seed'],
            )
            fold_splits = [(train_idx, val_idx)]
        else:
            skf = StratifiedKFold(
                n_splits=cfg['n_folds'],
                shuffle=True,
                random_state=cfg['seed'],
            )
            fold_splits = list(skf.split(indices, all_labels))

        for fold, (train_idx, val_idx) in enumerate(fold_splits):
            log(f"\n{'='*60}")
            log(f"FOLD {fold+1}/{cfg['n_folds']} "
                f"(train={len(train_idx)}, val={len(val_idx)})")
            log(f"{'='*60}")

            # .tolist() prevents int64 overflow in NCCL collectives
            train_ds = Subset(full_dataset, train_idx.tolist())
            val_ds = Subset(full_dataset, val_idx.tolist())

            train_labels = [all_labels[i] for i in train_idx]
            class_weights = get_class_weights(train_labels, device)
            log(f"Class weights: {class_weights.cpu().numpy()}")

            # Train sampler
            train_sampler = DistributedSampler(train_ds, shuffle=True) if use_ddp else None

            train_loader = DataLoader(
                train_ds,
                batch_size=cfg['batch_size'],
                sampler=train_sampler,
                shuffle=(train_sampler is None),
                num_workers=4,
                pin_memory=True,
                collate_fn=collate_fn,
                drop_last=True,
            )

            val_loader = DataLoader(
                val_ds,
                batch_size=cfg['batch_size'] * 2,
                shuffle=False,
                num_workers=4,
                pin_memory=True,
                collate_fn=collate_fn,
                drop_last=False,
            )

            # Fresh model each fold
            model = HierarchicalTransformer(cfg, n_genes=n_genes).to(device)
            if use_ddp:
                model = DDP(
                    model,
                    device_ids=[local_rank],
                    find_unused_parameters=False,
                )

            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            log(f"Model parameters: {n_params:,}")

            ce_criterion = nn.CrossEntropyLoss(weight=class_weights)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=cfg['lr'],
                weight_decay=cfg['weight_decay'],
            )

            warmup_sched = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lr_lambda=lambda ep: warmup_lambda(ep, cfg['warmup_epochs']),
            )
            cosine_sched = CosineAnnealingLR(
                optimizer,
                T_max=max(1, cfg['epochs'] - cfg['warmup_epochs']),
                eta_min=1e-6,
            )

            scaler = torch.amp.GradScaler('cuda')

            best_val_auc = 0.0
            best_ckpt = os.path.join(cfg['output_dir'], f'hier_best_fold_256_5k{fold+1}.pt')
            patience = 15
            patience_ctr = 0

            for epoch in range(1, cfg['epochs'] + 1):
                if use_ddp and train_sampler is not None:
                    train_sampler.set_epoch(epoch)

                train_loss, train_ce, train_mse, train_auc = train_epoch(
                    model, train_loader, optimizer, ce_criterion,
                    scaler, device, cfg['grad_clip'], epoch, cfg,
                )

                # ── Val: rank 0 evaluates, broadcasts to all ranks ──
                if is_main():
                    val_loss, val_ce, val_mse, val_auc, val_acc = eval_epoch(
                        model, val_loader, ce_criterion, device, epoch, cfg,
                    )
                else:
                    val_loss, val_ce, val_mse, val_auc, val_acc = 0.0, 0.0, 0.0, 0.0, 0.0

                if use_ddp:
                    val_tensor = torch.tensor(
                        [val_loss, val_ce, val_mse, val_auc, val_acc],
                        device=device,
                    )
                    dist.broadcast(val_tensor, src=0)
                    val_loss, val_ce, val_mse, val_auc, val_acc = val_tensor.tolist()

                if epoch <= cfg['warmup_epochs']:
                    warmup_sched.step()
                else:
                    cosine_sched.step()

                lr_now = optimizer.param_groups[0]['lr']
                log(
                    f"Ep {epoch:3d} | lr {lr_now:.2e} | "
                    f"train loss {train_loss:.4f} ce {train_ce:.4f} mse {train_mse:.4f} auc {train_auc:.4f} | "
                    f"val loss {val_loss:.4f} ce {val_ce:.4f} mse {val_mse:.4f} auc {val_auc:.4f} acc {val_acc:.4f}"
                )

                # DDP-safe early stopping (same pattern as your bug fix)
                improved = (val_auc > best_val_auc) if is_main() else False
                if use_ddp:
                    imp_tensor = torch.tensor([float(improved)], device=device)
                    dist.broadcast(imp_tensor, src=0)
                    improved = imp_tensor.item() > 0.5

                if improved:
                    best_val_auc = val_auc
                    patience_ctr = 0
                    if is_main():
                        state = model.module.state_dict() if use_ddp else model.state_dict()
                        torch.save({
                            'epoch': epoch,
                            'state_dict': state,
                            'val_auc': val_auc,
                            'config': cfg,
                            'n_genes': n_genes,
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


if __name__ == '__main__':
    main()

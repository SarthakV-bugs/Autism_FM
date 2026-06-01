"""
Evaluate a hierarchical checkpoint with rich diagnostics:
- AUC
- F1 / precision / recall at best threshold
- Confusion matrix (TP / FP / TN / FN)
- False-positive statistics
- Per-sample CSV with outcome type

Usage:
python evaluate_hier.py --checkpoint /path/to/hier_best_fold_256_5k2.pt --fold 2
python evaluate_hier.py --checkpoint /path/to/hier_best_fold_256_5k2.pt
"""

import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    classification_report,
    precision_recall_curve,
    f1_score,
    confusion_matrix,
)

from config import CONFIG
from dataset_hier import HierVariantDataset, load_label_map, collate_fn
from model_hier import HierarchicalTransformer


def compute_best_f1_metrics(y_true, prob_asd):
    """
    Sweep thresholds to find the one that maximises F1.
    Returns: best_thr, f1, precision, recall, acc, cm (tn, fp, fn, tp)
    """
    precision, recall, thresholds = precision_recall_curve(y_true, prob_asd)
    # thresholds has len = len(precision) - 1
    f1s = []
    thrs = []
    for p, r, t in zip(precision[:-1], recall[:-1], thresholds):
        if p + r == 0:
            f1s.append(0.0)
        else:
            f1s.append(2 * p * r / (p + r))
        thrs.append(t)

    best_idx = int(np.argmax(f1s))
    best_thr = float(thrs[best_idx])
    best_f1 = float(f1s[best_idx])

    y_pred = (prob_asd >= best_thr).astype(int)
    prec = float(f1_score(y_true, y_pred, average="binary", zero_division=0) * 0)  # placeholder
    # Recompute precision/recall/acc properly at this threshold
    from sklearn.metrics import precision_score, recall_score

    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return best_thr, best_f1, prec, rec, acc, (tn, fp, fn, tp), y_pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="If set, evaluate only the val split of this fold (1-indexed)",
    )
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ── Load checkpoint ──
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config", CONFIG)
    print(f"Checkpoint: epoch={ckpt['epoch']} val_auc={ckpt['val_auc']:.4f}")

    # ── Load hierarchical samples ──
    data_blob = torch.load(cfg["processed_pt"], weights_only=False)
    # Expect dict: {"samples": list_of_dicts, "n_genes": int, ...}
    if isinstance(data_blob, dict) and "samples" in data_blob:
        samples = data_blob["samples"]
        n_genes = data_blob.get("n_genes", None)
        if n_genes is None:
            # infer from max gene_id in samples
            all_gene_ids = torch.cat([s["gene_ids"].view(-1) for s in samples])
            n_genes = int(all_gene_ids[all_gene_ids >= 0].max().item())
            print(f"[Infer] n_genes={n_genes} from samples.")
    else:
        raise ValueError("processed_pt must be a dict with a 'samples' key for hierarchical data.")

    label_map = load_label_map(cfg["labels_csv"])
    dataset = HierVariantDataset(samples, label_map, soft_risk_map=None)

    # ── Optional: restrict to val fold used during training ──
    if args.fold is not None:
        from sklearn.model_selection import StratifiedKFold

        all_labels = [dataset[i]["label"].item() for i in range(len(dataset))]
        skf = StratifiedKFold(
            n_splits=cfg["n_folds"], shuffle=True, random_state=cfg["seed"]
        )
        splits = list(skf.split(np.arange(len(dataset)), all_labels))
        _, val_idx = splits[args.fold - 1]

        from torch.utils.data import Subset

        dataset = Subset(dataset, val_idx)
        print(f"Evaluating on fold {args.fold} val split ({len(dataset)} samples)")
    else:
        print(f"Evaluating on full dataset ({len(dataset)} samples)")

    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"] * 2,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    # ── Load model ──
    model = HierarchicalTransformer(cfg, n_genes=n_genes).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # ── Inference ──
    all_labels, all_probs, all_preds_05, all_ids = [], [], [], []

    with torch.no_grad():
        for batch in loader:
            emb = batch["embeddings"].to(device)
            mask = batch["mask"].to(device)
            gene_ids = batch["gene_ids"].to(device)
            labels = batch["label"]

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                out = model(emb, mask, gene_ids)
                logits = out["logits"]

            probs = torch.softmax(logits.float(), dim=-1)[:, 1]
            preds_05 = (probs >= 0.5).long()

            all_probs.extend(probs.cpu().numpy())
            all_preds_05.extend(preds_05.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_ids.extend(batch["sample_id"])

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    all_preds_05 = np.array(all_preds_05)

    # ── AUC / accuracy at 0.5 ──
    auc = roc_auc_score(all_labels, all_probs)
    acc_05 = accuracy_score(all_labels, all_preds_05)
    print(f"\nAUC (prob-based) : {auc:.4f}")
    print(f"Accuracy @0.5    : {acc_05:.4f}")
    print(
        "\nClassification report @0.5\n",
        classification_report(all_labels, all_preds_05, target_names=["control", "ASD"]),
    )

    # ── Best-threshold F1 and confusion matrix ──
    best_thr, best_f1, prec, rec, acc, (tn, fp, fn, tp), best_preds = compute_best_f1_metrics(
        all_labels, all_probs
    )
    print("\n=== Optimal-threshold metrics (max F1) ===")
    print(f"Best threshold    : {best_thr:.4f}")
    print(f"F1                : {best_f1:.4f}")
    print(f"Precision         : {prec:.4f}")
    print(f"Recall            : {rec:.4f}")
    print(f"Accuracy          : {acc:.4f}")
    print(f"Confusion matrix  : TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    # ── False-positive analysis at best threshold ──
    import pandas as pd

    df = pd.DataFrame(
        {
            "sample_id": all_ids,
            "label": all_labels,
            "prob_asd": all_probs,
            "pred_0.5": all_preds_05,
            "pred_best": best_preds,
        }
    )

    def outcome_type(row):
        if row["label"] == 1 and row["pred_best"] == 1:
            return "TP"
        if row["label"] == 0 and row["pred_best"] == 1:
            return "FP"
        if row["label"] == 0 and row["pred_best"] == 0:
            return "TN"
        return "FN"

    df["outcome"] = df.apply(outcome_type, axis=1)

    # Summary counts
    outcome_counts = df["outcome"].value_counts().to_dict()
    print("\nOutcome counts @best threshold:", outcome_counts)

    # False positives only
    fp_df = df[df["outcome"] == "FP"].copy()
    if not fp_df.empty:
        print(f"\nFalse positives @best threshold: {len(fp_df)}")
        print(
            "FP prob_asd stats: "
            f"mean={fp_df['prob_asd'].mean():.3f}, "
            f"min={fp_df['prob_asd'].min():.3f}, "
            f"max={fp_df['prob_asd'].max():.3f}"
        )
    else:
        print("\nNo false positives at best threshold (unlikely but great).")

    # ── Save per-sample CSV ──
    out_path = args.checkpoint.replace(".pt", "_hier_eval.csv")
    df.to_csv(out_path, index=False)
    print(f"\nPer-sample evaluation saved to: {out_path}")

    # ── Save FP-only CSV for deeper inspection ──
    if not fp_df.empty:
        fp_out = args.checkpoint.replace(".pt", "_hier_fp_only.csv")
        fp_df.to_csv(fp_out, index=False)
        print(f"False-positive subset saved to: {fp_out}")


if __name__ == "__main__":
    main()

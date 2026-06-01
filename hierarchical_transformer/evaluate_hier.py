#!/usr/bin/env python

import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report

from dataset_hier import HierVariantDataset, collate_fn, load_label_map, load_soft_risk_map
from model_hier import HierarchicalTransformer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    n_genes = ckpt["n_genes"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = torch.load(cfg["processed_pt"], weights_only=False)
    samples = data["samples"]

    label_map = load_label_map(cfg["labels_csv"])
    soft_map = load_soft_risk_map(cfg["soft_risk_csv"])

    dataset = HierVariantDataset(samples, label_map, soft_risk_map=soft_map)
    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"] * 2,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    model = HierarchicalTransformer(cfg, n_genes=n_genes).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    all_labels, all_probs, all_preds, all_ids = [], [], [], []

    with torch.no_grad():
        for batch in loader:
            emb = batch["embeddings"].to(device)
            mask = batch["mask"].to(device)
            gene_ids = batch["gene_ids"].to(device)
            labels = batch["label"].to(device)

            out = model(emb, mask, gene_ids)
            logits = out["logits"]
            probs = torch.softmax(logits.float(), dim=-1)[:, 1]
            preds = logits.float().argmax(dim=-1)

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_ids.extend(batch["sample_id"])

    auc = roc_auc_score(all_labels, all_probs)
    acc = accuracy_score(all_labels, all_preds)
    print(f"AUC : {auc:.4f}")
    print(f"Accuracy : {acc:.4f}")
    print(
        classification_report(
            all_labels, all_preds, target_names=["control", "ASD"]
        )
    )

    out_df = pd.DataFrame(
        {
            "sample_id": all_ids,
            "label": all_labels,
            "pred": all_preds,
            "prob_asd": all_probs,
        }
    )
    out_path = args.checkpoint.replace(".pt", "_predictions.csv")
    out_df.to_csv(out_path, index=False)
    print(f"Predictions saved to: {out_path}")


if __name__ == "__main__":
    main()
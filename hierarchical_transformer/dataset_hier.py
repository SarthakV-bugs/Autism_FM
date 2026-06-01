# dataset_hier.py

import torch
import pandas as pd
from torch.utils.data import Dataset


def _norm_sid(s):
    return str(s).replace(".gvcf", "").strip()


def load_label_map(csv_path: str):
    df = pd.read_csv(csv_path).copy()

    def to_label(x):
        s = str(x).strip().upper()
        if s in ("1", "TRUE"):
            return 1
        return 0

    df["label"] = df["asd"].map(to_label)
    df["subject_sp_id"] = df["subject_sp_id"].astype(str).map(_norm_sid)
    label_map = dict(zip(df["subject_sp_id"], df["label"]))
    n_asd = sum(v == 1 for v in label_map.values())
    n_ctrl = sum(v == 0 for v in label_map.values())
    print(f"[Labels] ASD={n_asd}, control={n_ctrl}, total={len(label_map)}")
    return label_map


def load_soft_risk_map(csv_path: str):
    df = pd.read_csv(csv_path).copy()
    df["sample_id"] = df["sample_id"].astype(str).map(_norm_sid)
    if "prob" in df.columns:
        col = "prob"
    elif "prob_asd" in df.columns:
        col = "prob_asd"
    elif "soft_risk" in df.columns:
        col = "soft_risk"
    else:
        raise ValueError("soft_risk_csv must have 'prob' or 'prob_asd' or 'soft_risk'.")
    soft_map = dict(zip(df["sample_id"], df[col].astype(float)))
    print(f"[SoftRisk] entries: {len(soft_map)} from {csv_path}")
    return soft_map


class HierVariantDataset(Dataset):
    """
    Each item:
      embeddings: [L, D]
      mask      : [L]
      gene_ids  : [L]
      label     : 0/1
      soft_risk : float (optional)
    """

    def __init__(self, samples, label_map, soft_risk_map=None):
        self.items = []
        skipped = 0
        soft_miss = 0

        for s in samples:
            sid = _norm_sid(s["sample_id"])
            if sid not in label_map:
                skipped += 1
                continue

            item = {
                "embeddings": s["embeddings"],
                "mask": s["mask"],
                "gene_ids": s["gene_ids"],
                "label": torch.tensor(label_map[sid], dtype=torch.long),
                "sample_id": sid,
            }

            if soft_risk_map is not None:
                if sid in soft_risk_map:
                    item["soft_risk"] = torch.tensor(soft_risk_map[sid], dtype=torch.float32)
                else:
                    soft_miss += 1

            self.items.append(item)

        if skipped > 0:
            print(f"[Dataset] Skipped {skipped} samples missing labels.")
        if soft_risk_map is not None and soft_miss > 0:
            print(f"[Dataset] Missing soft_risk for {soft_miss} samples.")
        print(f"[Dataset] Built dataset with {len(self.items)} samples.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def collate_fn(batch):
    out = {
        "embeddings": torch.stack([b["embeddings"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
        "gene_ids": torch.stack([b["gene_ids"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]),
        "sample_id": [b["sample_id"] for b in batch],
    }
    if "soft_risk" in batch[0]:
        out["soft_risk"] = torch.stack([b["soft_risk"] for b in batch])
    return out